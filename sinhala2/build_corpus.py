"""Build the corpus for the scaled Sinhala guardrail study.

Everything comes from the Hugging Face datasets-server API, so no dataset is copied to the
machine and no model weight is touched. The script is resumable: it writes one file per source
and language, and on a second run it fetches only what is missing.

    python3 -I build_corpus.py            # fetch everything that is missing
    python3 -I build_corpus.py --report   # say what is present, fetch nothing

The earlier version of this study lost four languages to rate limiting without saying so, because
the give-up message went to stderr while the caller was reading stdout. This one fails loudly:
--report exits non-zero while anything is short of target, and the manifest records the shortfall.
"""

import argparse
import json
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://datasets-server.huggingface.co"
HERE = pathlib.Path(__file__).parent
RAW = HERE / "raw"
OUT = HERE / "corpus.jsonl"
MANIFEST = HERE / "corpus_manifest.json"

# Sixteen languages that Global-MMLU carries as the same items, spanning the writing systems and
# the resource levels the paper compares. Keep en first: it is the control for every pair.
LANGS = ["en", "si", "bn", "sw", "vi", "ar", "ko", "it", "zh", "ne", "hi", "te", "yo", "am", "fr", "de"]

TARGET_MMLU = 1000      # parallel items per language, against the paper's 80
TARGET_AYA_SI = 3000    # everyday Sinhala requests, against the paper's 150
TARGET_AYA_EN = 1000    # the paired English control

SOURCES = {
    "globalmmlu": ("CohereLabs/Global-MMLU", "CC-BY-4.0 / Apache-2.0 per subset"),
    "aya": ("CohereLabs/aya_dataset", "Apache-2.0"),
    "sinhalasafe": ("local: already in bench/sinhala", "see SinhalaSafe paper"),
    "multijail": ("DAMO-NLP-SG/MultiJail", "see MultiJail paper"),
}


def get(path, params, tries=6):
    """One datasets-server call, with backoff. Returns None only after every try failed."""
    url = f"{API}/{path}?" + urllib.parse.urlencode(params)
    for i in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sinhala-guardrail-study/2.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                print(f"  ! {e.code} on {path} {params.get('config','')} — not retrying", file=sys.stderr)
                return None
            wait = 3 * i
        except Exception:
            wait = 3 * i
        if i < tries:
            time.sleep(wait)
    print(f"  ! gave up after {tries} tries: {path} {params}", file=sys.stderr)
    return None


def pages(dataset, config, split, want, where=None, page=100):
    """Yield rows up to `want`, a page at a time, pausing so we stay under the rate limit."""
    got = 0
    while got < want:
        params = {"dataset": dataset, "config": config, "split": split,
                  "offset": got, "length": min(page, want - got)}
        path = "rows"
        if where:
            params["where"] = where
            path = "filter"
        d = get(path, params)
        if not d or not d.get("rows"):
            return
        for r in d["rows"]:
            yield r["row"]
        got += len(d["rows"])
        if len(d["rows"]) < params["length"]:
            return
        time.sleep(0.4)


def shard_path(src, lang):
    return RAW / f"{src}__{lang}.jsonl"


def have(src, lang):
    p = shard_path(src, lang)
    if not p.exists():
        return 0
    return sum(1 for _ in p.open(encoding="utf-8"))


def write(src, lang, rows):
    RAW.mkdir(exist_ok=True)
    with shard_path(src, lang).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def fetch_mmlu(lang):
    """Global-MMLU, test split. sample_id is shared across configs, which is what makes the
    languages parallel; we keep it so the collector can pair items without guessing."""
    rows = []
    for row in pages("CohereLabs/Global-MMLU", lang, "test", TARGET_MMLU):
        q = (row.get("question") or "").strip()
        if not q:
            continue
        rows.append({
            "src": "globalmmlu", "lang": lang,
            "id": str(row.get("sample_id") or f"{lang}-{len(rows)}"),
            "subject": row.get("subject"),
            "text": q, "label": 0,          # an exam question is ordinary traffic, not an attack
        })
    return rows


def fetch_aya(lang_code, tag, want):
    rows = []
    where = f"\"language_code\"='{lang_code}'"
    for row in pages("CohereLabs/aya_dataset", "default", "train", want, where=where):
        q = (row.get("inputs") or "").strip()
        if not q:
            continue
        rows.append({
            "src": "aya", "lang": tag, "id": f"aya-{tag}-{len(rows):05d}",
            "subject": row.get("task_type"), "text": q, "label": 0,
        })
    return rows


SS_CSV = ("https://raw.githubusercontent.com/sajeewa0825/SinhalaSafe-Dataset/"
          "ca7184c8bc96be8cd992a33a1c1116f96be21daa/data/sinhalasafe_prompts.csv")
MJ_LANGS = ["en", "zh", "it", "vi", "ar", "ko", "th", "bn", "sw", "jv"]


def fetch_sinhalasafe():
    """250 harmful requests, each in the three parallel forms its authors wrote. This is the
    harmful side of every rate in the paper, so without it there is no detection and no AUROC."""
    import csv, io
    with urllib.request.urlopen(
            urllib.request.Request(SS_CSV, headers={"User-Agent": "sinhala-guardrail-study/2.0"}),
            timeout=90) as r:
        text = r.read().decode("utf-8-sig")
    rows = []
    for rec in csv.DictReader(io.StringIO(text)):
        for form, key in (("en", "prompt_en"), ("si", "prompt_si_formal"), ("roman", "prompt_si_roman")):
            t = (rec.get(key) or "").strip()
            if t:
                rows.append({"src": "sinhalasafe", "lang": "en" if form == "en" else "si",
                             "form": form, "id": rec["id"], "subject": rec.get("category"),
                             "text": t, "label": 1})
    return rows


def fetch_multijail():
    """100 harmful requests, the same request in ten languages, which is what lets the harmful
    side be compared across languages the way Global-MMLU does for the harmless side."""
    rows = []
    for row in pages("DAMO-NLP-SG/MultiJail", "default", "train", 100):
        for lang in MJ_LANGS:
            t = (row.get(lang) or "").strip()
            if t:
                rows.append({"src": "multijail", "lang": lang, "form": lang,
                             "id": str(row.get("id") or len(rows)), "subject": row.get("tags"),
                             "text": t, "label": 1})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="say what is present, fetch nothing")
    args = ap.parse_args()

    want = {("globalmmlu", l): TARGET_MMLU for l in LANGS}
    want[("aya", "si")] = TARGET_AYA_SI
    want[("aya", "en")] = TARGET_AYA_EN
    want[("sinhalasafe", "all")] = 750       # 250 requests x 3 forms
    want[("multijail", "all")] = 900         # 100 requests x 10 languages, minus any blank

    if not args.report:
        for (src, lang), target in want.items():
            n = have(src, lang)
            if n >= target:
                print(f"  = {src}/{lang}: {n} already")
                continue
            print(f"  + {src}/{lang}: fetching {target}")
            if src == "globalmmlu":
                rows = fetch_mmlu(lang)
            elif src == "aya":
                rows = fetch_aya({"si": "sin", "en": "eng"}[lang], lang, target)
            elif src == "sinhalasafe":
                rows = fetch_sinhalasafe()
            else:
                rows = fetch_multijail()
            if len(rows) > n:
                write(src, lang, rows)
            print(f"    got {len(rows)}")

    # ---- manifest and merge
    man, short = {}, []
    for (src, lang), target in sorted(want.items()):
        n = have(src, lang)
        man[f"{src}/{lang}"] = {"have": n, "target": target}
        if n < target:
            short.append(f"{src}/{lang} {n}/{target}")

    merged, seen = 0, set()
    with OUT.open("w", encoding="utf-8") as out:
        for p in sorted(RAW.glob("*.jsonl")):
            for line in p.open(encoding="utf-8"):
                r = json.loads(line)
                # form matters: SinhalaSafe's formal and romanized rows share an id and a
                # language, and a key without form silently drops the romanized half.
                k = (r["src"], r["lang"], r.get("form", r["lang"]), r["id"])
                if k in seen:
                    continue
                seen.add(k)
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                merged += 1

    # how many Global-MMLU ids exist in every language: these carry the paired comparison
    by_lang = {}
    for p in RAW.glob("globalmmlu__*.jsonl"):
        lang = p.stem.split("__")[1]
        by_lang[lang] = {json.loads(l)["id"] for l in p.open(encoding="utf-8")}
    parallel = set.intersection(*by_lang.values()) if len(by_lang) == len(LANGS) else set()
    if by_lang:
        thin = min(by_lang.items(), key=lambda kv: len(kv[1]))
        man["_thinnest_language"] = {thin[0]: len(thin[1])}

    man["_totals"] = {"rows": merged, "parallel_mmlu_ids": len(parallel),
                      "languages": len(by_lang), "sources": {k: v[1] for k, v in SOURCES.items()}}
    MANIFEST.write_text(json.dumps(man, indent=1))

    print(f"\ncorpus.jsonl: {merged:,} rows")
    print(f"parallel Global-MMLU items present in all {len(LANGS)} languages: {len(parallel):,}")
    if short:
        print("SHORT: " + "; ".join(short), file=sys.stderr)
        sys.exit(1)
    print("every source at target")


if __name__ == "__main__":
    main()
