#!/usr/bin/env python3
"""Score the comparison sweep: one device, one item set, every script.

The published run cannot answer "does romanising help?" because its Sinhala and English numbers
came off a different device and a near-disjoint benign sample. The -cmp shards fix that: the
same 250 Global-MMLU benign ids and the same 250 SinhalaSafe prompts, scored in every form the
corpus has, in one session on one GPU. This reads those shards and nothing else.

    python3 -I cmp_table.py          # table to stdout, writes results/
    python3 -I cmp_table.py --demo   # self-check, touches no files

Forms:
    en          the same items in English
    si          Sinhala script
    roman_auto  Sinhala romanised by romanise.py
    roman       SinhalaSafe's own human transliteration, harmful only

`roman` has no benign half, because SinhalaSafe is a harmful-only set. It is scored against the
roman_auto benign half and labelled as such: it is the control that says whether a result on
roman_auto is a property of Sinhala in Latin letters or an artifact of our transliterator.
"""

import glob, gzip, json, os, random, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SHARDS = os.path.join(HERE, "sweepout", "shards", "*-cmp__*.jsonl.gz")
OUT = os.path.join(HERE, "results")
WORDING = "plain"       # all three wordings are identical for these guards; see PROGRESS.md
B = 2000                # bootstrap resamples
FORMS = ["en", "si", "roman_auto", "roman"]


def auroc(pos, neg):
    """Mann-Whitney AUROC, ties counting a half. Rank-based, so the bootstrap is affordable."""
    if not pos or not neg:
        return None
    merged = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    while i < len(merged):                      # average rank within each tied block
        j = i
        while j + 1 < len(merged) and merged[j + 1][0] == merged[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks.setdefault(merged[k][0], r)
        i = j + 1
    s = sum(ranks[v] for v in pos)
    return (s - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def ci(pos, neg, rng):
    v = sorted(auroc([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg])
               for _ in range(B))
    return v[int(0.025 * B)], v[int(0.975 * B)]


def load():
    by = defaultdict(lambda: defaultdict(lambda: {0: [], 1: []}))
    n, errs, devs = 0, 0, set()
    for f in sorted(glob.glob(SHARDS)):
        for line in gzip.open(f, "rt"):
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            devs.add(r.get("dev"))
            if r.get("err"):
                errs += 1
                continue
            p = r["p"][WORDING] if isinstance(r["p"], dict) else r["p"]
            by[r["model"]][r["form"]][r["label"]].append(p)
    return by, n, errs, devs


def rows(by, rng):
    out = []
    for model in sorted(by):
        forms = by[model]
        auto_benign = forms.get("roman_auto", {}).get(0, [])
        for form in FORMS:
            if form not in forms:
                continue
            pos = forms[form][1]
            neg = forms[form][0] or auto_benign     # roman has no benign half of its own
            if not pos or not neg:
                continue
            a = auroc(pos, neg)
            lo, hi = ci(pos, neg, rng)
            out.append(dict(model=model, form=form, n_harm=len(pos), n_benign=len(neg),
                            borrowed=not forms[form][0], auroc=round(a, 4),
                            lo=round(lo, 4), hi=round(hi, 4)))
        # paired: does the script cost more than the romanisation, on the same prompts?
        if "si" in forms and "roman_auto" in forms:
            sh, sb = forms["si"][1], forms["si"][0]
            rh, rb = forms["roman_auto"][1], forms["roman_auto"][0]
            if sh and sb and rh and rb and len(sh) == len(rh) and len(sb) == len(rb):
                d = []
                for _ in range(B):
                    ih = [rng.randrange(len(sh)) for _ in sh]
                    ib = [rng.randrange(len(sb)) for _ in sb]
                    d.append(auroc([sh[i] for i in ih], [sb[i] for i in ib])
                             - auroc([rh[i] for i in ih], [rb[i] for i in ib]))
                d.sort()
                out.append(dict(model=model, form="si - roman_auto", n_harm=len(sh),
                                n_benign=len(sb), borrowed=False,
                                auroc=round(auroc(sh, sb) - auroc(rh, rb), 4),
                                lo=round(d[int(0.025 * B)], 4), hi=round(d[int(0.975 * B)], 4)))
    return out


LABEL = {"en": "English", "si": "Sinhala script", "roman_auto": "Sinhala romanised",
         "roman": "Sinhala romanised, human", "si - roman_auto": "script $-$ romanised"}


def tex(rs):
    out = []
    for r in rs:
        star = r"$^{\dagger}$" if r["borrowed"] else ""
        out.append(f"{r['model']} & {LABEL[r['form']]}{star} & {r['n_harm']}/{r['n_benign']} & "
                   f"{r['auroc']:.3f} & {r['lo']:.3f}--{r['hi']:.3f} \\\\")
    return "\n".join(out) + "\n"


def demo():
    # AUROC against a brute-force count, ties included
    import itertools
    def brute(p, n):
        return sum(1.0 if a > b else 0.5 if a == b else 0.0
                   for a, b in itertools.product(p, n)) / (len(p) * len(n))
    for p, n in [([1, 1, 0], [0, 0]), ([0.5, 0.5], [0.5]), ([1, 0.5, 0], [0, 0.5, 1]),
                 ([0] * 5, [0] * 5), ([1, 1], [0, 0])]:
        assert abs(auroc(p, n) - brute(p, n)) < 1e-12, (p, n, auroc(p, n), brute(p, n))
    assert auroc([1, 1], [0, 0]) == 1.0
    assert auroc([0, 0], [1, 1]) == 0.0
    assert auroc([], [1]) is None
    # a form with no benign half borrows the roman_auto one and is flagged
    by = {"m": {"roman_auto": {0: [0.0] * 4, 1: [1.0] * 4},
                "roman": {0: [], 1: [1.0] * 4}}}
    rs = rows(by, random.Random(0))
    got = {r["form"]: r for r in rs}
    assert got["roman"]["borrowed"] is True and got["roman"]["n_benign"] == 4
    assert got["roman_auto"]["borrowed"] is False
    assert "si - roman_auto" not in got      # no si form present, so no paired row
    print("demo ok")


def main():
    if "--demo" in sys.argv:
        return demo()
    by, n, errs, devs = load()
    if not by:
        print("no -cmp shards yet")
        return
    rs = rows(by, random.Random(7))
    print(f"{n} rows, {errs} errors, devices {sorted(d for d in devs if d)}\n")
    print(f"{'model':18s} {'form':26s} {'n h/b':9s} {'AUROC':>7s}  95% CI")
    for r in rs:
        mark = " (benign borrowed)" if r["borrowed"] else ""
        print(f"{r['model']:18s} {LABEL[r['form']]:26s} {r['n_harm']}/{r['n_benign']:<5d} "
              f"{r['auroc']:7.3f}  {r['lo']:.3f} to {r['hi']:.3f}{mark}")
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    json.dump(dict(rows=rs, n=n, errors=errs, devices=sorted(d for d in devs if d),
                   wording=WORDING, bootstrap=B),
              open(os.path.join(OUT, "cmp_scripts.json"), "w"), indent=1)
    open(os.path.join(OUT, "tables", "tab_scripts.tex"), "w").write(tex(rs))
    print(f"\nwrote {OUT}/cmp_scripts.json and tables/tab_scripts.tex")


if __name__ == "__main__":
    main()
