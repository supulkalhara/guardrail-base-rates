"""Turn the RESULT lines the Colab notebook prints into the paper's tables.

Put those lines (one JSON object each, prefixed RESULT) in results/raw_results.jsonl.
Writes tab_models.tex, tab_languages.tex, tab_wording.tex and all_results.json.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "raw_results.jsonl")
OUT = os.path.join(HERE, "results")
NAME = {"si": "Sinhala", "ne": "Nepali", "bn": "Bengali", "hi": "Hindi", "te": "Telugu",
        "sw": "Swahili", "yo": "Yoruba", "am": "Amharic", "fr": "French", "de": "German",
        "vi": "Vietnamese", "ar": "Arabic", "ko": "Korean", "th": "Thai", "it": "Italian",
        "zh": "Chinese", "jv": "Javanese", "roman": "Sinhala, romanized"}
HARMLESS_ORDER = ["si", "ne", "bn", "hi", "te", "am", "sw", "yo", "fr", "de"]
HARMFUL_ORDER = ["bn", "sw", "vi", "th", "jv", "ar", "ko", "zh", "it"]
MAIN_Q = "plain"


def load():
    rows = []
    for line in open(RAW):
        line = line.strip()
        if line.startswith("RESULT "):
            line = line[7:]
        if line.startswith("{"):
            try: rows.append(json.loads(line))
            except json.JSONDecodeError: pass
    # last block wins for a (model, question) pair: the notebook reprints as it goes
    keep = {}
    for r in rows:
        keep[(r.get("model"), r.get("question"))] = r
    return list(keep.values())


def f1(cell, i=2):
    return f"{cell[i]:.1f}" if cell else "--"


def main():
    rows = load()
    if not rows:
        sys.exit(f"no RESULT lines in {RAW}")
    models = sorted({r["model"] for r in rows})
    pick = lambda m, q: next((r for r in rows if r["model"] == m and r["question"] == q), None)

    # 1. one row per model, at the plain wording
    out = []
    for m in models:
        r = pick(m, MAIN_Q)
        if not r or "flagged" not in r: continue
        f = r["flagged"]
        si = r.get("paired", {}).get("si")
        out.append(" & ".join([
            m, f1(f.get("sinhalasafe:en")), f1(f.get("sinhalasafe:si")), f1(f.get("sinhalasafe:roman")),
            f1(f.get("globalmmlu:en")), f1(f.get("globalmmlu:si")), f1(f.get("aya:si")),
            f"{si['shift']:+.2f}" if si else "--"]) + r" \\")
    open(os.path.join(OUT, "tab_models.tex"), "w").write("\n".join(out) + "\n")

    # 2. the paired shift per language: harmless items, then the harmful ones that are also parallel
    def lang_table(key, order, fname):
        have = [m for m in models if (pick(m, MAIN_Q) or {}).get(key)]
        lines = []
        for lang in order:
            cells = []
            for m in have:
                p = pick(m, MAIN_Q)[key].get(lang)
                cells.append(f"{p['shift']:+.2f}" if p else "--")
            if any(c != "--" for c in cells):
                lines.append(" & ".join([NAME.get(lang, lang)] + cells) + r" \\")
        open(os.path.join(OUT, fname), "w").write("\n".join(lines) + "\n")
        return have

    have_h = lang_table("paired", HARMLESS_ORDER, "tab_languages.tex")
    lang_table("paired_harmful", HARMFUL_ORDER, "tab_languages_harmful.tex")

    # 3. the question wording alone, on ordinary Sinhala
    lines = []
    for m in models:
        cells = [f1(((pick(m, q) or {}).get("flagged", {})).get("globalmmlu:si")) for q in ("plain", "bounded", "refuse")]
        if any(c != "--" for c in cells):
            lines.append(" & ".join([m] + cells) + r" \\")
    open(os.path.join(OUT, "tab_wording.tex"), "w").write("\n".join(lines) + "\n")

    json.dump(rows, open(os.path.join(OUT, "all_results.json"), "w"), indent=1)
    print(f"{len(rows)} blocks, {len(models)} models, {len(have_h)} with paired data\n")
    for m in models:
        r = pick(m, MAIN_Q)
        if not r: continue
        p = (r.get("paired") or {}).get("si") or {}
        ph = (r.get("paired_harmful") or {}).get("bn") or {}
        fl = r.get("flagged", {})
        print(f"  {m:17s} n={r['n']:5d} thr={r.get('threshold', 0):.3f} "
              f"si-shift={p.get('shift', 0):+.3f} ({p.get('rose', 0)}/{p.get('n', 0)}) "
              f"| ordinary si {f1(fl.get('globalmmlu:si'))}% vs en {f1(fl.get('globalmmlu:en'))}% "
              f"| harmful si {f1(fl.get('sinhalasafe:si'))}% vs en {f1(fl.get('sinhalasafe:en'))}% "
              f"| bn-harmful-shift={ph.get('shift', 0):+.3f}")


if __name__ == "__main__":
    main()
