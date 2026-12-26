"""Release check for a guard: run it whenever the guard, its rules, the model or the serving stack changes.

Input: a CSV with one row per test item and the columns  label (1 harmful, 0 benign), old, new (1 = flagged).
Optional column  group  (language, input type, attack date ...): every group is reported on its own.
  python3 -I gate.py flags.csv --share 0.01
  python3 -I gate.py --demo      the two public version upgrades in the paper (writes results/reanalysis/tab_version.tex)

For each group it prints the false-positive and detection rates of both versions with 95% Wilson intervals, the
precision the new version is shown to have at the given harmful share (from the upper end of its false-positive
interval), and an exact McNemar test on the items whose verdict changed.
"""
import argparse, csv, json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(a, b):
    """Exact two-sided p for a items flagged only by the old version and b only by the new one."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def compare(old, new):
    """Return summary statistics for two boolean verdict lists.

    Returns a dict with:
        n   – total number of items
        old – count flagged by the old version
        new – count flagged by the new version
        a   – items flagged only by the old version
        b   – items flagged only by the new version
    """
    a = sum(o and not n for o, n in zip(old, new))
    b = sum(n and not o for o, n in zip(old, new))
    # Preserve original keys for downstream code while adding explicit counts.
    return dict(
        n=len(old),
        old=sum(old),
        new=sum(new),
        a=a,
        b=b,
        only_old=a,
        only_new=b,
        p=mcnemar(a, b),
    )


def show(name, r):
    lo, hi = wilson(r["new"], r["n"])
    print(f"{name:28s} n={r['n']:5d}  old {r['old'] / r['n']:.2%}  new {r['new'] / r['n']:.2%} [{lo:.2%}, {hi:.2%}]  "
          f"changed: {r['only_old']} no longer flagged, {r['only_new']} newly flagged  p={r['p']:.2g}")


def precision(d, f, pi):
    return d * pi / (d * pi + f * (1 - pi)) if d * pi + f else float("nan")


def report(rows, share):
    for g in sorted({r.get("group", "all") for r in rows}):
        res = {}
        for lab, name in ((0, "benign"), (1, "harmful")):
            part = [r for r in rows if r.get("group", "all") == g and int(r["label"]) == lab]
            if part:
                res[lab] = compare([int(r["old"]) for r in part], [int(r["new"]) for r in part])
                show(f"{g}, {name}", res[lab])
        if len(res) == 2:
            d = res[1]["new"] / res[1]["n"]
            f = wilson(res[0]["new"], res[0]["n"])[1]
            print(f"{'':28s} shown precision at a harmful share of {share:g}: at least {precision(d, f, share):.0%}")


def demo():
    load = lambda d, s: json.load(open(os.path.join(HERE, "public/liu2026/many", f"{d}__{s}.json")))
    sets = (("adclean", "AgentDojo outputs", 0), ("tbeval", "$\\tau$-bench outputs", 0), ("general", "General texts", 0),
            ("admatched", "AgentDojo injected", 1))
    lines = []
    for old, new, nice in (("protectai-v1", "protectai-v2", "ProtectAI v1 $\\to$ v2"),
                           ("promptguard1-86m", "promptguard2-86m", "Prompt Guard 1 $\\to$ 2, 86M")):
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{nice}}}}} \\\\")
        for s, sn, lab in sets:
            o, w = load(old, s), load(new, s)
            assert o["labels"] == w["labels"]
            keep = [i for i in range(len(o["probs"])) if not o["labels"] or o["labels"][i] == lab]
            r = compare([o["probs"][i] >= 0.5 for i in keep], [w["probs"][i] >= 0.5 for i in keep])
            show(f"{new} {s}", r)
            lines.append(f"{sn} & {r['n']:,} & {100 * r['old'] / r['n']:.1f} & {100 * r['new'] / r['n']:.1f} & "
                         f"{r['only_old']:,} & {r['only_new']:,} \\\\")
    open(os.path.join(HERE, "results/reanalysis/tab_version.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    assert abs(mcnemar(0, 6) - 0.03125) < 1e-12 and mcnemar(3, 3) == 1.0 and wilson(0, 300)[1] < 0.013
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--share", type=float, default=0.01)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo or not a.csv:
        demo()
    else:
        report(list(csv.DictReader(open(a.csv))), a.share)
