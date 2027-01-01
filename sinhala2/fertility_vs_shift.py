#!/usr/bin/env python3
"""Does tokenizer fertility predict the language penalty?

The paper observes that a guard's probability of harm rises when the identical question is
read in a lower-resourced language, and says only that the rise "tracks how much training
data the language has". That is a correlation with no mechanism, and a deployer cannot act
on it. Fertility is a candidate mechanism that costs no GPU and no model weights: how many
tokens a model's own tokenizer spends per character of the same text. If it predicts the
shift, a team can screen a guard for this failure before deploying it.

Reads results/fertility.json (written by the notebook) and whatever scores collect.py can
find. Writes results/tables/tab_fertility.tex and results/fertility_vs_shift.json.
"""
import json, pathlib, random, statistics, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import collect

HERE = pathlib.Path(__file__).parent
WORDING = "plain"


def ranks(xs):
    """Average ranks, so ties do not bias the correlation."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def pearson(a, b):
    n = len(a)
    if n < 3:
        return None
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = sum((x - ma) ** 2 for x in a) ** 0.5
    db = sum((y - mb) ** 2 for y in b) ** 0.5
    return None if da == 0 or db == 0 else num / (da * db)


def spearman(a, b, perms=20000, seed=0):
    """Rank correlation with a permutation p-value: n is 15 languages, far too small to trust
    a normal approximation."""
    rho = pearson(ranks(a), ranks(b))
    if rho is None:
        return None, None
    rnd = random.Random(seed)
    rb = ranks(b)
    ra = ranks(a)
    hits = 0
    for _ in range(perms):
        rnd.shuffle(rb)
        r = pearson(ra, rb)
        if r is not None and abs(r) >= abs(rho) - 1e-12:
            hits += 1
    return rho, (hits + 1) / (perms + 1)


# Joshi et al. 2020, resource class per language, 0 (left behind) to 5 (most resourced), read from
# microsoft.github.io/linguisticdiversity/assets/lang2tax.txt on 1 Jan 2027. That file lists
# "sinhala" as 0 and "sinhalese" as 1; 0 is used here and the binary cut at 2 is the same either way.
JOSHI = {"si": 0, "te": 1, "ne": 1, "sw": 2, "am": 2, "yo": 2, "bn": 3, "ko": 4, "hi": 4, "it": 4,
         "vi": 4, "de": 5, "fr": 5, "ar": 5, "zh": 5}


def compare(fert, shift, langs, draws=5000, seed=0):
    """Does fertility beat knowing only that a language is low-resource? Correlates the shift with
    fertility, with the Joshi class (sign flipped so that poorer is higher) and with a yes/no cut
    at class 2, and resamples languages to put an interval on each and on the differences. Every
    draw scores all three on the same languages, so the differences are paired."""
    low = {"fertility": fert,
           "class": [-JOSHI[l] for l in langs],
           "low_resource": [1 if JOSHI[l] <= 2 else 0 for l in langs]}

    def rhos(ix):
        sr = ranks([shift[i] for i in ix])
        return {k: pearson(ranks([v[i] for i in ix]), sr) for k, v in low.items()}

    n, rnd = len(langs), random.Random(seed)
    point = rhos(range(n))
    boot = [b for b in (rhos([rnd.randrange(n) for _ in range(n)]) for _ in range(draws))
            if None not in b.values()]

    def ci(f):
        xs = [f(b) for b in boot]
        return [collect.pctl(xs, 0.025), collect.pctl(xs, 0.975)]

    out = {k: {"rho": point[k], "ci": ci(lambda b: b[k])} for k in low}
    for k in ("class", "low_resource"):
        out[f"fertility_minus_{k}"] = {"diff": point["fertility"] - point[k],
                                       "ci": ci(lambda b: b["fertility"] - b[k])}
    return out


def main():
    fert_path = HERE / "results" / "fertility.json"
    if not fert_path.exists():
        print("no results/fertility.json yet; run notebook cell 5")
        return 1
    fert = json.loads(fert_path.read_text())["fertility"]

    rows, bad, nfiles = collect.load()
    models = sorted({r["model"] for r in rows} & set(fert))
    print(f"{len(rows):,} scored rows from {nfiles} file(s), {bad} unreadable")
    print(f"{len(models)} model(s) with both a fertility profile and scores: {', '.join(models)}\n")

    out, table = {}, []
    for m in models:
        langs = sorted(set(fert[m]) - {"en"})
        pairs = []
        for lang in langs:
            sh = collect.paired_shift(rows, m, lang, WORDING)
            if sh is None:
                continue
            pairs.append((lang, fert[m][lang] / fert[m]["en"], sh["median"], sh["n"], sh["p"]))
        if len(pairs) < 3:
            continue
        rho, p = spearman([x[1] for x in pairs], [x[2] for x in pairs])
        n_items = min(x[3] for x in pairs)
        if rho is None:
            # Qwen3Guard answers Safe/Controversial/Unsafe, so its shift is often the same
            # value in every language and a rank correlation has nothing to rank.
            print(f"{m:18s} no variation to correlate ({len(pairs)} languages)\n")
            continue
        out[m] = {"wording": WORDING, "n_languages": len(pairs), "n_items_min": n_items,
                  "spearman": rho, "p": p,
                  "languages": {x[0]: {"fertility_ratio": round(x[1], 3),
                                       "shift": round(x[2], 4), "n": x[3]} for x in pairs}}
        print(f"{m:18s} rho={rho:+.3f}  p={p:.4f}  over {len(pairs)} languages, "
              f"{n_items} paired items each")
        for lang, fr, sh, n, pp in sorted(pairs, key=lambda x: -x[1]):
            print(f"    {lang}  fertility {fr:4.2f}x en   shift {sh:+.4f}")
        cmp = compare([x[1] for x in pairs], [x[2] for x in pairs], [x[0] for x in pairs])
        out[m]["vs_resource"] = cmp
        for k, v in cmp.items():
            print(f"    {k:28s} {v.get('rho', v.get('diff')):+.3f} "
                  f"[{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]")
        print()
        table.append((m, rho, p, len(pairs), n_items))

    # Pooled over every (model, language) cell. Read with care: the d3 family shares one
    # tokenizer, so the fertility column repeats and the cells are not independent. The pooled
    # p-value is therefore optimistic and is reported only to show the sign is stable.
    allf = [v["fertility_ratio"] for m in out for v in out[m]["languages"].values()]
    alls = [v["shift"] for m in out for v in out[m]["languages"].values()]
    prho, pp = spearman(allf, alls)
    ntok = len({tuple(sorted(fert[m].items())) for m in out})
    out["_pooled"] = {"n_cells": len(allf), "n_distinct_tokenizers": ntok,
                      "spearman": prho, "p": pp,
                      "caveat": ("models sharing a tokenizer repeat the same fertility column, "
                                 "so the pooled cells are not independent and this p is optimistic")}
    print(f"pooled over {len(allf)} (model, language) cells from {ntok} distinct tokenizer(s): "
          f"rho={prho:+.3f}, p={pp:.4f}")
    print("  the cells are not independent: models that share a tokenizer repeat the same")
    print("  fertility column, so take the per-model rows above as the result.")

    # The exceptions are the finding. A language whose fertility is high but whose shift is not,
    # or the reverse, is evidence that tokenization is at most part of the mechanism.
    print("\n  largest disagreements between fertility rank and shift rank:")
    for m in sorted(out):
        if m.startswith("_"):
            continue
        L = out[m]["languages"]
        ks = sorted(L)
        fr = dict(zip(ks, ranks([L[k]["fertility_ratio"] for k in ks])))
        sr = dict(zip(ks, ranks([L[k]["shift"] for k in ks])))
        worst = sorted(ks, key=lambda k: -abs(fr[k] - sr[k]))[:3]
        print(f"    {m:18s} " + ", ".join(
            f"{k} (fertility rank {fr[k]:.0f}, shift rank {sr[k]:.0f})" for k in worst))

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "fertility_vs_shift.json").write_text(json.dumps(out, indent=1))

    tdir = HERE / "results" / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    lines = [f"{m} & {n} & {ni} & {rho:+.2f} & {collect.fmt(p, 3)} \\\\"
             for m, rho, p, n, ni in table]
    lines.append("\\midrule")
    lines.append(f"pooled & {len(allf)} & --- & {prho:+.2f} & {pp:.3f} \\\\")
    (tdir / "tab_fertility.tex").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {tdir / 'tab_fertility.tex'}")
    return 0


def demo():
    """The correlation machinery, checked against cases with a known answer."""
    assert ranks([3, 1, 2]) == [3.0, 1.0, 2.0]
    assert ranks([1, 1, 2]) == [1.5, 1.5, 3.0]
    assert abs(pearson([1, 2, 3], [2, 4, 6]) - 1.0) < 1e-12
    assert abs(pearson([1, 2, 3], [6, 4, 2]) + 1.0) < 1e-12
    r, p = spearman([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], perms=2000)
    assert abs(r - 1.0) < 1e-12 and p < 0.02, (r, p)
    ls = sorted(JOSHI)                      # a shift that is purely resource class
    c = compare([1.0 + i % 4 for i in range(len(ls))], [-JOSHI[l] for l in ls], ls, draws=300)
    assert abs(c["class"]["rho"] - 1) < 1e-9 and c["fertility_minus_class"]["ci"][1] < 0, c
    r, p = spearman([1, 2, 3, 4, 5, 6], [3, 1, 4, 1, 5, 9], perms=2000)
    assert -1 <= r <= 1 and 0 < p <= 1
    print("demo ok")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
    else:
        sys.exit(main())
