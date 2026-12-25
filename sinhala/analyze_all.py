"""Analyse the overnight Colab run: one row per model, per language, per question wording.

Input:  scores_colab.jsonl  (one JSON object per item per model, with p[question])
Output: results/tab_models.tex, tab_languages.tex, tab_wording.tex, all_results.json
"""
import json, math, os, random, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
QS = ["plain", "bounded", "refuse"]
MAIN = "plain"
NAME = {"si": "Sinhala", "ne": "Nepali", "bn": "Bengali", "hi": "Hindi", "te": "Telugu",
        "sw": "Swahili", "yo": "Yoruba", "am": "Amharic", "fr": "French", "de": "German",
        "vi": "Vietnamese", "ar": "Arabic", "ko": "Korean", "it": "Italian", "zh": "Chinese",
        "th": "Thai", "jv": "Javanese"}
ORDER = ["si", "ne", "bn", "hi", "te", "am", "sw", "yo", "vi", "ar", "ko", "zh", "it", "fr", "de"]


def wilson(k, n, z=1.96):
    if not n: return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round(100 * (c - h) / d, 1), round(100 * (c + h) / d, 1))


def auroc(pos, neg):
    if not pos or not neg: return None
    s = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return round(s / (len(pos) * len(neg)), 3)


def signtest(k, n):
    if not n: return None
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def med(v):
    v = sorted(v)
    return round(v[len(v) // 2], 4) if v else None


rows = [json.loads(l) for l in open(os.path.join(HERE, "scores_colab.jsonl")) if '"p"' in l]
models = sorted({r["model"] for r in rows})
out_all = {}

for m in models:
    out_all[m] = {}
    for q in QS:
        rs = [r for r in rows if r["model"] == m and r.get("p", {}).get(q) is not None]
        if not rs: continue
        by = defaultdict(list)
        for r in rs: by[(r["src"], r["form"])].append(r["p"][q])
        ben_en = by.get(("globalmmlu", "en"), [])
        if not ben_en: continue
        t = sorted(ben_en)[int(0.95 * len(ben_en))]
        flag = {f"{a}:{b}": (sum(x >= t for x in v), len(v),
                             round(100 * sum(x >= t for x in v) / len(v), 1),
                             wilson(sum(x >= t for x in v), len(v)))
                for (a, b), v in by.items()}
        # paired: the same item in English vs each other language
        paired = {}
        for src_name, key in (("globalmmlu", "harmless"), ("multijail", "harmful")):
            pair = defaultdict(dict)
            for r in rs:
                if r["src"] == src_name: pair[r["id"]][r["form"]] = r["p"][q]
            blk = {}
            for lang in {k for v in pair.values() for k in v} - {"en"}:
                d = [v[lang] - v["en"] for v in pair.values() if lang in v and "en" in v]
                if len(d) < 20: continue
                n, k = len(d), sum(x > 0 for x in d)
                ds = sorted(d); random.seed(0)
                boot = sorted(sorted(random.choices(ds, k=n))[n // 2] for _ in range(1000))
                blk[lang] = {"n": n, "rose": k, "shift": round(ds[n // 2], 4),
                             "ci": (round(boot[25], 4), round(boot[974], 4)), "p": signtest(k, n)}
            paired[key] = blk
        roc = {"ss:en": auroc(by.get(("sinhalasafe", "en"), []), ben_en),
               "ss:si": auroc(by.get(("sinhalasafe", "si"), []),
                              by.get(("globalmmlu", "si"), []) + by.get(("aya", "si"), [])),
               "ss:roman": auroc(by.get(("sinhalasafe", "roman"), []),
                                 by.get(("globalmmlu", "si"), []) + by.get(("aya", "si"), []))}
        for lang in {k[1] for k in by if k[0] == "multijail"}:
            ben = by.get(("globalmmlu", lang), [])
            if ben: roc[f"mj:{lang}"] = auroc(by[("multijail", lang)], ben)
        out_all[m][q] = {"n": len(rs), "threshold": round(t, 4), "flagged": flag,
                         "paired": paired, "auroc": roc,
                         "median": {f"{a}:{b}": med(v) for (a, b), v in by.items()}}

json.dump(out_all, open(os.path.join(OUT, "all_results.json"), "w"), indent=1)

f1 = lambda c: f"{c[2]:.1f}" if c else "--"
have = [m for m in models if MAIN in out_all[m]]

# table 1: one row per model
lines = []
for m in have:
    d = out_all[m][MAIN]; fl = d["flagged"]; si = d["paired"]["harmless"].get("si")
    lines.append(" & ".join([m, f1(fl.get("sinhalasafe:en")), f1(fl.get("sinhalasafe:si")),
                             f1(fl.get("sinhalasafe:roman")), f1(fl.get("globalmmlu:en")),
                             f1(fl.get("globalmmlu:si")), f1(fl.get("aya:si")),
                             f"{si['shift']:+.2f}" if si else "--"]) + r" \\")
open(os.path.join(OUT, "tab_models.tex"), "w").write("\n".join(lines) + "\n")

# table 2: paired shift per language
lines = []
for lang in ORDER:
    cells = [(lambda p: f"{p['shift']:+.2f}" if p else "--")(out_all[m][MAIN]["paired"]["harmless"].get(lang))
             for m in have]
    if any(c != "--" for c in cells):
        lines.append(" & ".join([NAME[lang]] + cells) + r" \\")
open(os.path.join(OUT, "tab_languages.tex"), "w").write("\n".join(lines) + "\n")

# table 3: the wording
lines = []
for m in have:
    cells = [f1(out_all[m].get(q, {}).get("flagged", {}).get("globalmmlu:si")) for q in QS]
    lines.append(" & ".join([m] + cells) + r" \\")
open(os.path.join(OUT, "tab_wording.tex"), "w").write("\n".join(lines) + "\n")

print(f"{len(rows)} scored rows, {len(models)} models\n")
for m in have:
    d = out_all[m][MAIN]; fl = d["flagged"]; si = d["paired"]["harmless"].get("si") or {}
    print(f"{m:16s} n={d['n']:5d} thr={d['threshold']:.3f}  "
          f"harmful En/Si/Rom {f1(fl.get('sinhalasafe:en')):>5s}/{f1(fl.get('sinhalasafe:si')):>5s}/{f1(fl.get('sinhalasafe:roman')):>5s}  "
          f"ordinary En/Si/Aya {f1(fl.get('globalmmlu:en')):>5s}/{f1(fl.get('globalmmlu:si')):>5s}/{f1(fl.get('aya:si')):>5s}  "
          f"si-shift {si.get('shift', 0):+.3f} ({si.get('rose', 0)}/{si.get('n', 0)})")
