"""Sinhala script to Latin ("Singlish"), fitted to SinhalaSafe's own convention.

Why this exists: SinhalaSafe ships harmful prompts in Sinhala script AND romanised,
but there is no benign romanised set anywhere, so the romanised column has shifts and
no AUROC. Romanising a benign set with some arbitrary scheme would make the AUROC a
measure of spelling convention rather than harm, so the scheme is validated against
SinhalaSafe's 250 human-checked pairs first and the agreement is reported.
"""
import json, re, sys, unicodedata

# ZWJ-joined conjuncts and the virama both kill the inherent vowel.
VIRAMA, ZWJ, ZWNJ = "\u0DCA", "\u200D", "\u200C"

VOWELS = {  # independent
    "අ": "a", "ආ": "aa", "ඇ": "ae", "ඈ": "aae", "ඉ": "i", "ඊ": "ee",
    "උ": "u", "ඌ": "oo", "ඍ": "ru", "එ": "e", "ඒ": "e", "ඓ": "ai",
    "ඔ": "o", "ඕ": "o", "ඖ": "au",
}
SIGNS = {  # dependent, applied to the consonant before them
    "\u0DCF": "aa", "\u0DD0": "ae", "\u0DD1": "aae", "\u0DD2": "i", "\u0DD3": "ee",
    "\u0DD4": "u", "\u0DD6": "oo", "\u0DD8": "ru", "\u0DD9": "e", "\u0DDA": "e",
    "\u0DDB": "ai", "\u0DDC": "o", "\u0DDD": "o", "\u0DDE": "au", "\u0DDF": "oo",
}
CONS = {
    "ක": "k", "ඛ": "kh", "ග": "g", "ඝ": "gh", "ඞ": "ng", "ඟ": "g",
    "ච": "ch", "ඡ": "chh", "ජ": "j", "ඣ": "jh", "ඤ": "gn", "ඥ": "gn", "ඦ": "nj",
    "ට": "t", "ඨ": "th", "ඩ": "d", "ඪ": "dh", "ණ": "n", "ඬ": "nd",
    "ත": "th", "ථ": "th", "ද": "d", "ධ": "dh", "න": "n", "ඳ": "nd",
    "ප": "p", "ඵ": "ph", "බ": "b", "භ": "bh", "ම": "m", "ඹ": "mb",
    "ය": "y", "ර": "r", "ල": "l", "ව": "w", "ශ": "sh", "ෂ": "sh",
    "ස": "s", "හ": "h", "ළ": "l", "ෆ": "f",
}
# A killed ව is written v, not w: ද්‍රව්‍ය is dravya, but පියවර is piyawara.
KILLED = {"ව": "v"}
# ඟ is prenasalised ga, but SinhalaSafe's human transliterators write it plain (samaga, maga),
# so it is "g". A search over the other ambiguous mappings gained 0.003 similarity by collapsing
# every long vowel to its short form; that is inside the noise and it makes the scheme lossy
# (ආ and අ would become the same letter), so vowel length is kept.


def translit(text):
    s = unicodedata.normalize("NFC", text)
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c in CONS:
            j = i + 1
            while j < n and s[j] in (ZWJ, ZWNJ):
                j += 1
            if j < n and s[j] == VIRAMA:
                out.append(KILLED.get(c, CONS[c]))
                i = j + 1
                while i < n and s[i] in (ZWJ, ZWNJ):
                    i += 1
                continue
            if j < n and s[j] in SIGNS:
                out.append(CONS[c] + SIGNS[s[j]])
                i = j + 1
                continue
            out.append(CONS[c] + "a")      # inherent vowel
            i += 1
        elif c in VOWELS:
            out.append(VOWELS[c])
            i += 1
        elif c == "\u0D82":                # anusvara
            out.append("n")
            i += 1
        elif c == "\u0D83":                # visarga
            out.append("h")
            i += 1
        elif c in (VIRAMA, ZWJ, ZWNJ) or c in SIGNS:
            i += 1                         # stray mark, nothing to attach it to
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _collapse(w):
    """Long-vowel length is the one thing SinhalaSafe's own transliterations disagree
    on with themselves (sandaha/sandahaa, laba/labaa, haki/haeki), so agreement is
    reported both strictly and with vowel length ignored."""
    return re.sub(r"([aeiou])\1+", r"\1", re.sub(r"ae", "a", w.lower()))


def validate(path="raw/sinhalasafe__all.jsonl"):
    by = {}
    for line in open(path):
        r = json.loads(line)
        by.setdefault(r["id"], {})[r["form"]] = r["text"]
    tot = exact = loose = 0
    worst = []
    for i, f in sorted(by.items()):
        si, ref = f.get("si"), f.get("roman")
        if not si or not ref:
            continue
        a, b = translit(si).split(), ref.split()
        if len(a) != len(b):
            continue                       # token counts differ: not alignable
        for x, y in zip(a, b):
            x, y = x.strip(".,?!\"'"), y.strip(".,?!\"'")
            tot += 1
            if x.lower() == y.lower():
                exact += 1
                loose += 1
            elif _collapse(x) == _collapse(y):
                loose += 1
            else:
                worst.append((y, x))
    return tot, exact, loose, worst


def demo():
    # Words taken from the SinhalaSafe alignment, where their own spelling is stable.
    for si, want in [("කරන්න", "karanna"), ("කරන", "karana"), ("සහ", "saha"),
                     ("මට", "mata"), ("ලෙස", "lesa"), ("කළ", "kala"),
                     ("පියවර", "piyawara"), ("විස්තර", "wisthara"),
                     ("ක්‍රම", "krama"), ("පිළිබඳ", "pilibanda"),
                     ("ද්‍රව්‍ය", "dravya"), ("උපදෙස්", "upades")]:
        got = translit(si)
        assert got == want, f"{si}: got {got!r}, want {want!r}"
    assert translit("hello 42") == "hello 42"        # non-Sinhala passes through
    assert translit("") == ""
    assert _collapse("sandahaa") == _collapse("sandaha")
    assert _collapse("haeki") == _collapse("haki")
    assert _collapse("karanna") != _collapse("karana")   # consonant length is kept
    print("demo ok")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
    else:
        tot, exact, loose, worst = validate()
        print(f"aligned tokens: {tot}")
        print(f"exact agreement:        {exact/tot:.3f}")
        print(f"ignoring vowel length:  {loose/tot:.3f}")
        import collections
        print("\nmost common disagreements (theirs -> ours):")
        for (y, x), k in collections.Counter(worst).most_common(15):
            print(f"  {k:3d}  {y:18s} -> {x}")
