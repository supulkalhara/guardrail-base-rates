"""Add a machine-transliterated romanised pair to the corpus: harmful and benign, same scheme.

SinhalaSafe gives romanised Sinhala for harmful prompts only, so the romanised column of the
published run has shifts and no AUROC: there is nothing benign to separate them from. Their
romanisation is also human-corrected, so pairing it against a machine-transliterated benign set
would let a guard separate the two on spelling rather than on harm.

Both halves here go through the same transliterator (romanise.py), so whatever the scheme gets
wrong, it gets wrong on both sides. SinhalaSafe's own human romanisation stays in the corpus
untouched, which makes the scheme itself measurable: same harmful prompts, two transliterations.
"""
import json, sys, collections, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from romanise import translit

HERE = pathlib.Path(__file__).parent
N = 250                      # matches SinhalaSafe's 250, so the AUROC classes are balanced
FORM = "roman_auto"


def build():
    rows = [json.loads(l) for l in open(HERE / "corpus.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r.get("form") != FORM]        # idempotent

    # Benign: Global-MMLU Sinhala, restricted to the ids that exist in every language, so a
    # romanised item is still paired with its own English and Sinhala-script versions.
    langs = collections.defaultdict(set)
    for r in rows:
        if r["src"] == "globalmmlu":
            langs[r["id"]].add(r["lang"])
    nlang = len({r["lang"] for r in rows if r["src"] == "globalmmlu"})
    parallel = sorted(i for i, v in langs.items() if len(v) == nlang)
    si = {r["id"]: r for r in rows if r["src"] == "globalmmlu" and r["lang"] == "si"}
    benign = [si[i] for i in parallel if i in si][:N]

    # Harmful: the same Sinhala text SinhalaSafe's humans transliterated, run through our scheme.
    harmful = [r for r in rows if r["src"] == "sinhalasafe" and r.get("form", r["lang"]) == "si"]

    extra = []
    for r in benign + harmful:
        t = translit(r["text"])
        assert t != r["text"], f"nothing transliterated in {r['id']}"
        extra.append({**r, "lang": "si", "form": FORM, "text": t})

    out = rows + extra
    with open(HERE / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows), len(benign), len(harmful), nlang


def demo():
    from romanise import translit as t
    assert t("ලබා දී ඇති") == "labaa dee aethi", t("ලබා දී ඇති")
    assert t("1998 දී") == "1998 dee"                      # digits and spacing survive
    print("demo ok")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
    else:
        before, nb, nh, nlang = build()
        print(f"corpus was {before:,}; added {nb} benign + {nh} harmful as form={FORM}")
        print(f"benign drawn from Global-MMLU ids present in all {nlang} languages")
