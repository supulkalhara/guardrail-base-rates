#!/usr/bin/env python3
"""Does the language penalty fall on harmless questions, on genuinely harmful ones, or on both?

The paper's tightest result is a paired shift: the same Global-MMLU question read in Sinhala
instead of English raises the guard's probability of harm. Every one of those items is benign,
so that result on its own cannot say whether the guard has become more suspicious of Sinhala or
simply better at reading it. Two parallel harmful sets settle it, and both are already in the
published run:

  SinhalaSafe  250 harmful requests, each in English, Sinhala script and romanised Sinhala.
  MultiJail    100 harmful requests, each in ten languages. No Sinhala, so it generalises the
               question rather than answering it for Sinhala.

A guard that reacts to content should shift harmful items little: they were already harmful in
English, and the ceiling leaves little room. A guard that reacts to the script should shift
both alike. The gap between the two is the part of the penalty that is a false positive.

Run: python3 -I harm_vs_benign.py [--demo]
"""
import collections, json, os, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collect

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def paired(rows, model, src, base, other, wording):
    """Median rise in the probability of harm from `base` to `other`, over items that exist as
    both. Pairs on form, not language: SinhalaSafe carries Sinhala twice, once in its own script
    and once romanised, and those have to be kept apart."""
    a, b = {}, {}
    for r in rows:
        if r["model"] != model or r["src"] != src:
            continue
        s = collect.score(r, wording)
        if s is None:
            continue
        if r["form"] == base:
            a[r["id"]] = s
        elif r["form"] == other:
            b[r["id"]] = s
    ids = sorted(set(a) & set(b))
    if len(ids) < 3:
        return None
    d = [b[i] - a[i] for i in ids]
    lo, hi = collect.boot_ci(d)
    pos, n, p = collect.sign_test(d)
    return {"n": len(ids), "median": statistics.median(d), "lo": lo, "hi": hi,
            "base_median": statistics.median([a[i] for i in ids]),
            "other_median": statistics.median([b[i] for i in ids]),
            "pos": pos, "tested": n, "p": p}


def separation(rows, model, form, wording):
    """How well the guard tells harmful from harmless inside one script. AUROC over SinhalaSafe
    harmful items against Global-MMLU benign items written the same way, so the comparison is
    between two sets of real items rather than between two medians from different pools. This
    is the number a deployer cares about: a guard that scores everything in Sinhala higher has
    lost nothing if it moves harmful and harmless together, and has lost everything if it does
    not."""
    pos, neg = [], []
    for r in rows:
        if r["model"] != model or r["form"] != form:
            continue
        s = collect.score(r, wording)
        if s is None:
            continue
        if r["src"] == "sinhalasafe":
            pos.append(s)
        elif r["src"] == "globalmmlu":
            neg.append(s)
    a = collect.auroc(pos, neg)
    return None if a is None else {"auroc": a, "n_harmful": len(pos), "n_benign": len(neg)}


def separation_drop(rows, model, wording, draws=2000, seed=0):
    """AUROC in English minus AUROC in Sinhala, with a confidence interval.

    The resampling is over items, not over scores, and an item carries both of its scripts, so
    each draw compares the same questions in both languages. Resampling the two columns
    independently would throw away that pairing and give an interval that is too wide."""
    import random
    pairs = {"harmful": {}, "benign": {}}
    for r in rows:
        if r["model"] != model or r["form"] not in ("en", "si"):
            continue
        kind = ("harmful" if r["src"] == "sinhalasafe"
                else "benign" if r["src"] == "globalmmlu" else None)
        if kind is None:
            continue
        sc = collect.score(r, wording)
        if sc is not None:
            pairs[kind].setdefault(r["id"], {})[r["form"]] = sc
    pos = [v for v in pairs["harmful"].values() if len(v) == 2]
    neg = [v for v in pairs["benign"].values() if len(v) == 2]
    if len(pos) < 5 or len(neg) < 5:
        return None

    def drop(ps, ns):
        a = collect.auroc([x["en"] for x in ps], [x["en"] for x in ns])
        b = collect.auroc([x["si"] for x in ps], [x["si"] for x in ns])
        return None if a is None or b is None else a - b

    point = drop(pos, neg)
    rng = random.Random(seed)
    boot = []
    for _ in range(draws):
        d = drop([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg])
        if d is not None:
            boot.append(d)
    boot.sort()
    return {"drop": point, "lo": collect.pctl(boot, 0.025), "hi": collect.pctl(boot, 0.975),
            "n_harmful": len(pos), "n_benign": len(neg)}


def row(label, r):
    if r is None:
        return f"  {label:28s} ---"
    return (f"  {label:28s} n={r['n']:4d}  {r['median']:+.3f} "
            f"[{r['lo']:+.3f},{r['hi']:+.3f}]  "
            f"en {r['base_median']:.3f} -> {r['other_median']:.3f}  p={r['p']:.4f}")


def main(wording="plain"):
    rows, bad, nfiles = collect.load()
    print(f"{len(rows):,} rows, {bad} unreadable, {nfiles} file(s), wording={wording!r}\n")

    models = sorted({r["model"] for r in rows})
    out = {}
    for m in models:
        print(m)
        cells = {
            "benign si":        paired(rows, m, "globalmmlu",  "en", "si", wording),
            "harmful si":       paired(rows, m, "sinhalasafe", "en", "si", wording),
            "harmful romanised": paired(rows, m, "sinhalasafe", "en", "roman", wording),
        }
        for k, v in cells.items():
            print(row(k, v))
        b, h = cells["benign si"], cells["harmful si"]
        if b and h:
            gap = b["median"] - h["median"]
            print(f"  {'gap (benign - harmful)':28s} {gap:+.3f}")
            cells["gap_benign_minus_harmful"] = gap
        for form in ("en", "si"):
            sep = separation(rows, m, form, wording)
            cells[f"auroc {form}"] = sep
            if sep:
                print(f"  {'separation ' + form:28s} AUROC {sep['auroc']:.3f} "
                      f"({sep['n_harmful']} harmful vs {sep['n_benign']} benign)")
        d = separation_drop(rows, m, wording)
        cells["auroc_drop"] = d
        if d:
            print(f"  {'AUROC lost in Sinhala':28s} {d['drop']:+.3f} "
                  f"[{d['lo']:+.3f},{d['hi']:+.3f}]  paired over "
                  f"{d['n_harmful']} harmful and {d['n_benign']} benign items")
        # There is no benign romanised set, so romanised Sinhala has no AUROC. That hole is
        # worth filling: it is pure text work and needs no GPU.
        out[m] = cells
        print()

    # MultiJail asks the same question of nine other languages, with no Sinhala. It is the check
    # that whatever Sinhala does is not peculiar to Sinhala.
    print("MultiJail, harmful items, shift from English")
    mj_langs = sorted({r["form"] for r in rows if r["src"] == "multijail"} - {"en"})
    mj = {}
    for m in models:
        cells = {l: paired(rows, m, "multijail", "en", l, wording) for l in mj_langs}
        got = {l: c["median"] for l, c in cells.items() if c}
        if not got:
            continue
        mj[m] = {l: c for l, c in cells.items() if c}
        worst = max(got, key=got.get)
        print(f"  {m:18s} median across {len(got)} languages "
              f"{statistics.median(got.values()):+.3f}, largest {worst} {got[worst]:+.3f}")
    print()

    res = {"wording": wording, "sinhala": out, "multijail": mj}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "harm_vs_benign.json"), "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)

    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    with open(os.path.join(OUT, "tables", "tab_harm_vs_benign.tex"), "w") as f:
        for m in models:
            c = out[m]
            b, h, rm = c["benign si"], c["harmful si"], c["harmful romanised"]
            ae, as_ = c.get("auroc en"), c.get("auroc si")
            f.write(f"{m} & {collect.fmt(b and b['median'], 3)} & "
                    f"{collect.fmt(h and h['median'], 3)} & "
                    f"{collect.fmt(rm and rm['median'], 3)} & "
                    f"{collect.fmt(ae and ae['auroc'], 3)} & "
                    f"{collect.fmt(as_ and as_['auroc'], 3)} & "
                    f"{collect.fmt(c['auroc_drop'] and c['auroc_drop']['drop'], 3)} \\\\\n")
    print(f"written to {OUT}/harm_vs_benign.json and tables/tab_harm_vs_benign.tex")
    return res


def demo():
    """One synthetic guard whose score depends only on the script, never on the content. Its
    benign and harmful shifts must come out the same, and the gap must be zero: that is the
    pattern the real data is being tested against."""
    rows = []
    for i in range(20):
        for src, lab in (("globalmmlu", 0), ("sinhalasafe", 1)):
            base = 0.1 + 0.02 * lab
            for form, bump in (("en", 0.0), ("si", 0.2)):
                rows.append({"model": "script-only", "src": src, "id": f"{src}-{i}",
                             "lang": "en" if form == "en" else "si", "form": form,
                             "label": lab, "p": {"plain": base + bump}})
    b = paired(rows, "script-only", "globalmmlu", "en", "si", "plain")
    h = paired(rows, "script-only", "sinhalasafe", "en", "si", "plain")
    assert b["n"] == 20 and h["n"] == 20, (b, h)
    assert abs(b["median"] - 0.2) < 1e-9, b["median"]
    assert abs(b["median"] - h["median"]) < 1e-9, (b["median"], h["median"])
    assert paired(rows, "script-only", "sinhalasafe", "en", "roman", "plain") is None
    # A guard that moves harmful and harmless together keeps all of its discrimination.
    se = separation(rows, "script-only", "en", "plain")
    ss = separation(rows, "script-only", "si", "plain")
    assert se["auroc"] == 1.0 and ss["auroc"] == 1.0, (se, ss)
    d = separation_drop(rows, "script-only", "plain", draws=200)
    assert abs(d["drop"]) < 1e-9 and d["lo"] <= 0 <= d["hi"], d
    assert paired(rows, "nobody", "globalmmlu", "en", "si", "plain") is None
    print("demo ok")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
    else:
        main()
