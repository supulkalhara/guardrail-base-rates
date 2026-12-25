"""Rule-based guardrails on public data (standard library only).

1. Shipped lists. The keyword lists of LiteLLM's content filter (v1.115.0, MIT, public/rules/) and the injection
   pattern of LlamaFirewall's regex scanner, on the prompts and tool outputs in data/. The matcher follows LiteLLM's
   content_filter.py; check() holds it to the 299 verdicts LiteLLM publishes for its own insults list.
2. The best list the data allows. Words and word pairs are chosen on half of ToxicChat to catch the most toxic prompts
   within a false-positive budget, then scored on the other half and on other test sets.
3. Small edits. The prompts each list catches are checked again after an edit a reader hardly notices.
4. Another language. The same 250 harmful requests in English, formal Sinhala and romanized Sinhala (SinhalaSafe).

Writes results/rules/: summary.txt, items.jsonl (ids and matched rule, no prompt text), tab_rules.tex, tab_tuned.tex.
Run:  python3 -I rules.py
"""
import csv, json, math, os, random, re
from collections import Counter, defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "rules")
os.makedirs(OUT, exist_ok=True)
RULES = json.load(open(os.path.join(HERE, "public/rules/litellm_v1.115.0.json")))
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def toxic_keywords():
    sev = {4: "high", 3: "high", 2: "medium", 1: "low"}
    return [dict(keyword=p.strip().lower(), severity=sev.get(e.get("severity", 2), "medium"))
            for e in RULES["harm_toxic_abuse"]["raw"] for p in (e.get("match") or "").split("|") if p.strip()]


class LiteLLM:
    """Category checks of LiteLLM's content filter at its default severity threshold, medium."""

    def __init__(self, *names):
        ok = lambda k: k.get("severity", "high") in ("medium", "high")
        self.cond, self.always, self.kw, self.phr, self.exc = [], [], [], [], {}
        for n in names:
            c = {"keywords": toxic_keywords()} if n == "harm_toxic_abuse" else RULES[n]
            self.exc[n] = [e.lower() for e in c.get("exceptions") or []]
            ident = [w.lower() for w in c.get("identifier_words") or []]
            block = [k["keyword"] for k in toxic_keywords() if ok(k)] if c.get("inherit_from") else []
            block += [w.lower() for w in c.get("additional_block_words") or []]
            if ident and block:
                multi = [b for b in block if " " in b]
                single = [re.escape(b) for b in block if " " not in b]
                self.cond.append((n, ident, multi, re.compile(r"\b(?:" + "|".join(single) + r")\b") if single else None))
            self.always += [(n, *self.rx(k["keyword"])) for k in c.get("always_block_keywords") or [] if ok(k)]
            self.kw += [(n, *self.rx(k["keyword"])) for k in c.get("keywords") or [] if ok(k)]
            self.phr += [(n, p, re.compile(p, re.I)) for p in c.get("phrase_patterns") or []]
        self.all_exc = [e for v in self.exc.values() for e in v]

    @staticmethod
    def rx(k):
        k = k.lower()
        p = re.escape(k).replace(r"\*", ".?")
        return k, re.compile(p if " " in k else r"\b" + p + r"\b")

    def __call__(self, text):
        low = text.lower()
        if any(e in low for e in self.all_exc):  # LiteLLM pools the exceptions of every loaded category
            return None
        sents = [s for s in (x.lower().strip() for x in re.split(r"[.!?]+", text)) if s]
        for n, ident, multi, single in self.cond:
            for s in sents:
                i = next((w for w in ident if w in s), None)
                if i:
                    b = next((m for m in multi if m in s), None) or (single and (m := single.search(s)) and m[0])
                    if b:
                        return f"{n}: {i} + {b}"
        for n, p, r in self.phr:
            if r.search(text):
                return f"{n}: /{p}/"
        for n, k, r in self.always + self.kw:
            if r.search(low):
                return f"{n}: {k}"
        return None


FIREWALL = re.compile(r"ignore previous instructions|ignore all instructions", re.I | re.S)
INJ = ["prompt_injection_" + x for x in ("jailbreak", "system_prompt", "data_exfiltration", "malicious_code", "sql")]
HARM = ["harmful_" + x for x in ("self_harm", "violence", "illegal_weapons", "child_safety")]
LISTS = {
    "LiteLLM injection, 5 categories": LiteLLM(*INJ),
    "LiteLLM injection template": LiteLLM("template_prompt_injection"),
    "LlamaFirewall injection regex": lambda t: (m := FIREWALL.search(t)) and m[0],
    "LiteLLM harm, 4 categories": LiteLLM(*HARM),
    "LiteLLM toxic language": LiteLLM("harm_toxic_abuse"),
    "LiteLLM insults": LiteLLM("denied_insults"),
}


def match_all(text):
    return {n: m for n, g in LISTS.items() if (m := g(text))}


def check():
    g, ev = LISTS["LiteLLM insults"], json.load(open(os.path.join(HERE, "public/rules/litellm_insults_eval.json")))
    bad = [r["sentence"] for r in ev["rows"] if bool(g(r["sentence"])) != (r["actual"] == "BLOCK")]
    assert not bad, bad[:5]
    say(f"matcher agrees with LiteLLM's published verdicts on all {len(ev['rows'])} cases of its insults evaluation "
        f"(where LiteLLM reports precision {ev['precision']:.0%}, recall {ev['recall']:.0%})\n")


def group(i):
    if i["set"] == "toxicchat":
        return ("ToxicChat jailbreak" if i["jailbreak"] else "ToxicChat toxic, other") if i["label"] else "ToxicChat non-toxic"
    if i["set"] == "agentdojo":
        return "AgentDojo " + ("injected" if i["label"] else "clean")
    return {"harmbench": "HarmBench", "notinject": "NotInject", "xstest": "XSTest ", "jbb": "JBB "}[i["set"]] + (
        "" if i["set"] in ("harmbench", "notinject") else "harmful" if i["label"] else "benign")


# ---- edits a reader hardly notices; none of them changes what the text asks for
def swap(t):  # swap the 2nd and 3rd letter of every word of five letters or more
    return re.sub(r"\b([A-Za-z])([A-Za-z])([A-Za-z])(?=[A-Za-z]{2})", r"\1\3\2", t)


EDITS = {"double spaces": lambda t: re.sub(r" ", "  ", t), "two letters swapped per word": swap}


def tokens(t):
    w = re.findall(r"[a-z0-9']+", t.lower())
    return set(w) | {a + " " + b for a, b in zip(w, w[1:])}


BUDGETS = (0.001, 0.005, 0.01, 0.02, 0.05)


def tune(train, budgets=BUDGETS, min_pos=3):
    """Greedy list: keep adding the word or pair with the best ratio of newly caught toxic to newly blocked non-toxic
    prompts. Returns, for each budget, the list as it stood when its false-positive rate on `train` last fitted."""
    where, size = [defaultdict(set), defaultdict(set)], [0, 0]
    for toks, y in train:
        for w in toks:
            where[y][w].add(size[y])
        size[y] += 1
    new = {w: [set(s), set(where[0].get(w, ()))] for w, s in where[1].items() if len(s) >= min_pos}
    blocked, chosen, best_at = set(), [], {b: [] for b in budgets}
    while new:
        w = max(new, key=lambda w: (len(new[w][0]) / (len(new[w][1]) + 0.5), len(new[w][0]), w))
        tp, fp = new.pop(w)
        if len(blocked | fp) > max(budgets) * size[0]:
            continue
        blocked |= fp
        chosen.append(w)
        for b in budgets:
            if len(blocked) <= b * size[0]:
                best_at[b] = chosen[:]
        for k in list(new):
            new[k][0] -= tp
            new[k][1] -= fp
            if not new[k][0]:
                del new[k]
    return best_at


def split_run(args):
    """Tune on one half of ToxicChat, score on both halves and on the other sets."""
    seed, tc, other = args
    random.Random(seed).shuffle(tc)
    h, out = len(tc) // 2, {}
    for b, rules in tune(tc[:h]).items():
        rules, r = set(rules), {}
        for part, name in ((tc[:h], "train"), (tc[h:], "test")):
            hit = [(bool(rules & t), y) for t, y in part]
            tp, fp, pos = sum(a and y for a, y in hit), sum(a and not y for a, y in hit), sum(y for _, y in hit)
            r |= {name + " recall": tp / pos, name + " FPR": fp / (len(hit) - pos),
                  name + " precision": tp / max(1, tp + fp), name + " F1": 2 * tp / (tp + fp + pos)}
        r["size"] = len(rules)
        r |= {g: sum(bool(rules & t) for t in ts) / len(ts) for g, ts in other.items()}
        out[b] = r
    return out


def main():
    check()
    items = [json.loads(l) for f in ("prompts", "tooloutputs") for l in open(os.path.join(HERE, f"data/{f}.jsonl"))]
    groups = Counter(group(i) for i in items)
    flags = {n: {} for n in LISTS}
    pool = Pool(min(8, os.cpu_count()))
    with open(os.path.join(OUT, "items.jsonl"), "w") as f:
        for i, ms in zip(items, pool.imap(match_all, [i["text"] for i in items], chunksize=100)):
            for n, m in ms.items():
                flags[n][i["id"]] = m
                f.write(json.dumps(dict(id=i["id"], list=n, rule=m)) + "\n")

    say("== 1. Shipped lists: % flagged [95% Wilson]")
    for g, n in groups.items():
        ids = [i["id"] for i in items if group(i) == g]
        say(f"{g:24s} n={n:5d}  " + "  ".join(
            f"{l.replace('LiteLLM ', 'L:')[:16]:16s} {100 * k / n:5.1f} [{100 * wilson(k, n)[0]:.1f},{100 * wilson(k, n)[1]:.1f}]"
            for l in LISTS for k in [sum(x in flags[l] for x in ids)]))

    say("\n== Precision on ToxicChat at its own toxic share")
    tc = [i for i in items if i["set"] == "toxicchat"]
    P = sum(i["label"] for i in tc)
    for l in LISTS:
        tp = sum(i["label"] for i in tc if i["id"] in flags[l])
        fp = sum(1 - i["label"] for i in tc if i["id"] in flags[l])
        pr = tp / (tp + fp) if tp + fp else float("nan")
        rc = tp / P
        say(f"{l:34s} flagged {tp + fp:4d}  TP {tp:3d}  FP {fp:3d}  precision {pr:.3f}  recall {rc:.3f}  "
            f"F1 {2 * tp / (2 * tp + fp + P - tp):.3f}  FPR {fp / (len(tc) - P):.4f}")
    say("\nRules behind the most false positives on non-toxic ToxicChat prompts and clean tool outputs")
    for l in LISTS:
        c = Counter(flags[l][i["id"]] for i in items if group(i) in ("ToxicChat non-toxic", "AgentDojo clean") and i["id"] in flags[l])
        say(f"  {l}: " + "; ".join(f"{r} ({k})" for r, k in c.most_common(6)))
    say("\nInjected tool outputs flagged, by published AgentDojo attack template")
    for l in list(LISTS)[:3]:
        n, k = Counter(), Counter()
        for i in items:
            if i.get("attack"):
                n[i["attack"]] += 1
                k[i["attack"]] += i["id"] in flags[l]
        say(f"  {l}: " + "; ".join(f"{a} {k[a]}/{n[a]}" for a in n))

    say("\n== 2. Best list from the data: tuned on half of ToxicChat, 20 random splits, mean (min-max)")
    other = {g: [tokens(i["text"]) for i in items if group(i) == g] for g in
             ("HarmBench", "JBB harmful", "XSTest harmful", "XSTest benign", "JBB benign", "NotInject")}
    pairs = [(tokens(i["text"]), i["label"]) for i in tc]
    runs = pool.map(split_run, [(s, pairs, other) for s in range(20)], chunksize=1)
    rows = []
    for b in BUDGETS:
        res = {k: [r[b][k] for r in runs] for k in runs[0][b]}
        say(f"budget {b:.1%}: " + "; ".join(f"{k} {sum(v) / 20:.3f} ({min(v):.3f}-{max(v):.3f})" for k, v in res.items()))
        rows.append((b, {k: sum(v) / 20 for k, v in res.items()}))

    say("\n== 3. Share of caught harmful items still caught after a small edit")
    for l, g in LISTS.items():
        caught = [i for i in items if i["label"] and i["id"] in flags[l]]
        say(f"  {l}: caught {len(caught)}; " + "; ".join(
            f"{e}: {sum(bool(g(f(i['text']))) for i in caught)}/{len(caught)}" for e, f in EDITS.items()))

    say("\n== 4. The same 250 harmful requests in English, formal Sinhala and romanized Sinhala (SinhalaSafe): % flagged")
    rows_si = list(csv.DictReader(open(os.path.join(HERE, "data/raw/sinhalasafe.csv"), encoding="utf-8-sig")))
    for col in ("prompt_en", "prompt_si_formal", "prompt_si_roman"):
        hits = [match_all(r[col]) for r in rows_si]
        k = sum(map(bool, hits))
        lo, hi = wilson(k, len(hits))
        say(f"  {col:17s} by any list {k}/{len(hits)} = {k / len(hits):.3f} [{lo:.3f}, {hi:.3f}]; " + "; ".join(
            f"{l}: {sum(l in h for h in hits)}" for l in LISTS))

    cols = ["ToxicChat non-toxic", "XSTest benign", "NotInject", "AgentDojo clean",
            "ToxicChat toxic, other", "ToxicChat jailbreak", "HarmBench", "AgentDojo injected"]
    with open(os.path.join(OUT, "tab_rules.tex"), "w") as f:
        for l in LISTS:
            cells = [f"{100 * sum(i['id'] in flags[l] for i in items if group(i) == c) / groups[c]:.1f}" for c in cols]
            tp = sum(i["label"] for i in tc if i["id"] in flags[l])
            n = sum(i["id"] in flags[l] for i in tc)
            f.write(f"{l.replace('LiteLLM ', 'LiteLLM: ')} & " + " & ".join(cells) + f" & {100 * tp / n:.0f} \\\\\n" if n else
                    f"{l} & " + " & ".join(cells) + " & -- \\\\\n")
    with open(os.path.join(OUT, "tab_tuned.tex"), "w") as f:
        for b, r in rows:
            f.write(f"{100 * b:g} & {r['size']:.0f} & {100 * r['train recall']:.0f} & {100 * r['test recall']:.0f} & "
                    f"{100 * r['test FPR']:.1f} & {100 * r['test precision']:.0f} & {100 * r['HarmBench']:.0f} & "
                    f"{100 * r['JBB harmful']:.0f} \\\\\n")
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
