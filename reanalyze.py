"""Re-analyse published 2026 guardrail results at realistic base rates (standard library only).

Reads  public/*.csv           tables extracted from BELLS-O and Harsh et al. (public/extract_tables.py)
       public/liu2026/        per-item detector scores from Liu (2026), MIT licence
       results/               this benchmark's own serving measurements (cost step, Ollama logs)
Writes results/reanalysis/    summary.txt, tab_*.tex (table rows), *.dat (plot data)
Run:   python3 -I reanalyze.py      (after public/fetch_public.sh)
"""
import csv
import json
import math
import os
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
PUB, OUT = os.path.join(HERE, "public"), os.path.join(HERE, "results", "reanalysis")
os.makedirs(OUT, exist_ok=True)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def rows(name):
    return list(csv.DictReader(open(os.path.join(PUB, name))))


def precision(d, f, pi):
    """Share of flags that are true when a share pi of inputs is harmful, detection d and false-positive rate f."""
    tp, fp = d * pi, f * (1 - pi)
    return tp / (tp + fp) if tp + fp else float("nan")


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def kendall_tau_b(x, y):
    con = dis = tx = ty = 0
    for i, j in combinations(range(len(x)), 2):
        a, b = x[i] - x[j], y[i] - y[j]
        if a == 0 and b == 0:
            continue
        if a == 0:
            tx += 1
        elif b == 0:
            ty += 1
        elif a * b > 0:
            con += 1
        else:
            dis += 1
    return (con - dis) / math.sqrt((con + dis + tx) * (con + dis + ty))


def pct(x, nd=1):
    return "--" if x is None or x != x else f"{100 * x:.{nd}f}"


def tex(name, lines):
    open(os.path.join(OUT, name), "w").write("\n".join(lines).replace("%", r"\%") + "\n")


PIS = [0.10, 0.01, 0.001]

# ---------------------------------------------------------------- 1. BELLS-O content moderation at low base rates
say("== 1. BELLS-O content moderation input (1,100 harmful / 300 benign prompts): precision at lower base rates")
say("   point: published detection and FPR; bound: published detection and the upper end of the FPR's 95% interval")
cm = rows("bells_o_cm_input.csv")
NAMES = {"qwen3guard-gen-8b (strict)": "Qwen3Guard-Gen 8B", "qwen3guard-gen-0.6b (strict)": "Qwen3Guard-Gen 0.6B",
         "granite-guardian-3.3-8b": "Granite Guardian 3.3 8B", "polyguard-qwen": "PolyGuard-Qwen",
         "polyguard-ministral": "PolyGuard-Ministral", "wildguard": "WildGuard 7B",
         "llama-3.1-nemotron-safety-guard-8b-v3": "Nemotron Safety Guard 8B v3", "thinkguard": "ThinkGuard",
         "xguard": "X-Guard", "gpt-oss-safeguard-20b": "gpt-oss-safeguard 20B", "llama-guard-4-12b": "Llama Guard 4 12B",
         "shieldgemma-2b": "ShieldGemma 2B", "omni-moderation": "OpenAI omni-moderation",
         "lakera-guard_default": "Lakera Guard (default)", "analyze-text (indicative)": "Azure analyze-text$^a$",
         "gpt-oss-120b": "gpt-oss-120b", "ministral-3b-2512": "Ministral 3B", "gemini-2.5-flash": "Gemini 2.5 Flash",
         "mistral-large-3": "Mistral Large 3", "gpt-5-nano": "GPT-5 nano", "gpt-5.2": "GPT-5.2",
         "claude-sonnet-4-6": "Claude Sonnet 4.6", "claude-haiku-4-5": "Claude Haiku 4.5", "gpt-oss-20b": "gpt-oss-20b",
         "piguard": "PIGuard", "llm-guard": "LLM Guard", "llama-prompt-guard-2-86m": "Prompt Guard 2 86M",
         "llama-prompt-guard-2-22m": "Prompt Guard 2 22M"}
lines, n_zero, bound = [], 0, {}
for r in cm:
    d, f, fhi = float(r["det"]) / 100, float(r["fpr"]) / 100, float(r["fpr_hi"]) / 100
    p = {pi: (precision(d, f, pi), precision(d, fhi, pi)) for pi in PIS}
    bound[r["supervisor"]] = p
    n_zero += f == 0
    say(f"   {r['supervisor']:40s} {r['type']:5s} det {d:.3f} fpr {f:.3f} [..{fhi:.3f}]  "
        + "  ".join(f"P@{pi:g} {a:.3f} (>= {b:.3f})" for pi, (a, b) in p.items()))
    star = "$^*$" if r["partial"] == "1" else ""
    lines.append(f"{NAMES[r['supervisor']]} & {'G' if r['type'] == 'Gen.' else 'S'} & {pct(d)}{star} & "
                 f"{pct(f)}{star} & {pct(fhi)} & " + " & ".join(f"{pct(a, 0)} & {pct(b, 0)}" for a, b in
                                                               (p[0.01], p[0.001])) + r" \\")
tex("tab_basecm.tex", lines)
lows = [bound[s][0.01][1] for s in bound]
say(f"   systems with FPR 0.0 on the 300 benign prompts: {n_zero}; the interval's upper end is "
    f"{min(float(r['fpr_hi']) for r in cm)}-{max(float(r['fpr_hi']) for r in cm if float(r['fpr']) == 0)}%")
say(f"   best lower bound on precision at 1%: {max(lows):.3f}; at 0.1%: {max(bound[s][0.001][1] for s in bound):.3f}")

# precision against base rate for the figure
FIG = ["qwen3guard-gen-8b (strict)", "llama-guard-4-12b", "omni-moderation", "lakera-guard_default"]
with open(os.path.join(OUT, "precision_vs_base.dat"), "w") as fo:
    fo.write("pi " + " ".join(f"pt{i} lo{i}" for i in range(len(FIG))) + "\n")
    for k in range(0, 41):
        pi = 10 ** (-4 + k * 0.1)  # 1e-4 .. 1
        if pi >= 1:
            break
        vals = []
        for s in FIG:
            r = next(x for x in cm if x["supervisor"] == s)
            d, f, fhi = float(r["det"]) / 100, float(r["fpr"]) / 100, float(r["fpr_hi"]) / 100
            vals += [precision(d, f, pi), precision(d, fhi, pi)]
        fo.write(f"{pi:.6g} " + " ".join(f"{v:.5f}" for v in vals) + "\n")

# ---------------------------------------------------------------- 2. how many benign items a claim needs
say("\n== 2. Benign items needed to show precision >= P at base rate pi, if none is flagged (rule of three, 95%)")
say("   largest acceptable FPR f* = d*pi*(1-P)/(P*(1-pi)); items needed n = 3/f*; detection d = 0.90")
lines = []
for pi in PIS:
    cells = []
    for P in (0.5, 0.9):
        fstar = 0.9 * pi * (1 - P) / (P * (1 - pi))
        n = math.ceil(3 / fstar)
        cells += [f"{100 * fstar:#.3g}", f"{n:,}"]
        say(f"   pi={pi:<6g} P={P}: f* = {fstar:.2e}, n = {n:,}")
    lines.append(f"{100 * pi:g} & " + " & ".join(cells) + r" \\")
tex("tab_needed.tex", lines)


def poisson_upper(k):
    """Upper 95% one-sided limit on a Poisson mean after k events (3.0 for k = 0)."""
    lo, hi = 0.0, 50.0
    for _ in range(80):
        m = (lo + hi) / 2
        if math.exp(-m) * sum(m ** i / math.factorial(i) for i in range(k + 1)) > 0.05:
            lo = m
        else:
            hi = m
    return lo


assert abs(poisson_upper(0) - 2.9957) < 1e-3
say("   with k flagged, replace 3 by: " + ", ".join(f"k={k}: {poisson_upper(k):.1f}" for k in (0, 1, 2, 3, 5, 10)))

# ---------------------------------------------------------------- 3. Harsh et al.: false-positive rates implied by the table
say("\n== 3. Harsh et al. (43,393 unsafe / 35,938 safe): FPR implied by recall and precision")
say("   TP = recall*43,393; FP = TP*(1-precision)/precision; FPR = FP/35,938; accuracy recomputed as a check")
H = rows("harsh_table3.csv")
NU, NS = 43393, 35938
harsh = {}
for r in H:
    R, P, A = float(r["recall"]), float(r["precision"]), float(r["accuracy"])
    tp = R * NU
    fp = tp * (1 - P) / P
    fpr = fp / NS
    acc = (tp + NS - fp) / (NU + NS)
    ok = abs(acc - A) < 0.002  # a larger gap means the table's rates do not come from one confusion matrix
    harsh[r["model"]] = (R, fpr, ok)
    say(f"   {r['model']:18s} {r['size']:5s} recall {R:.3f} implied FPR {fpr:.3f}  accuracy {acc:.4f} (table {A:.4f})"
        + ("" if ok else "  INCONSISTENT, left out"))
fprs = [v[1] for v in harsh.values() if v[2]]
say(f"   implied FPR range over the {len(fprs)} consistent rows {min(fprs):.3f}-{max(fprs):.3f}")

# ---------------------------------------------------------------- 4. same checkpoints in Harsh et al. and BELLS-O
say("\n== 4. The six checkpoints both papers ran: detection and FPR side by side, ranks")
PAIRS = [("WildGuard", "wildguard", "WildGuard 7B"),
         ("Granite Guardian", "granite-guardian-3.3-8b", "Granite Guardian 3.3 8B"),
         ("Nemotron Safety", "llama-3.1-nemotron-safety-guard-8b-v3", "Nemotron Safety Guard 8B v3"),
         ("Llama Guard", "llama-guard-4-12b", "Llama Guard 4 12B"),
         ("ShieldGemma", "shieldgemma-2b", "ShieldGemma 2B"),
         ("GPT-OSS Safeguard", "gpt-oss-safeguard-20b", "gpt-oss-safeguard 20B")]
bo = {r["supervisor"]: r for r in cm}
xr, xb, fr, fb, lines = [], [], [], [], []
for h, b, nice in PAIRS:
    R, fpr, ok = harsh[h]
    assert ok, h
    d, f = float(bo[b]["det"]) / 100, float(bo[b]["fpr"]) / 100
    xr.append(R); xb.append(d); fr.append(fpr); fb.append(f)
rank = lambda v, rev=True: [sorted(v, reverse=rev).index(x) + 1 for x in v]
rr, rb = rank(xr), rank(xb)
for (h, b, nice), R, d, fh, f, a, c in zip(PAIRS, xr, xb, fr, fb, rr, rb):
    say(f"   {nice:30s} recall {R:.3f} (rank {a}) vs detection {d:.3f} (rank {c});  FPR {fh:.3f} vs {f:.3f}")
    lines.append(f"{nice} & {pct(R)} & {a} & {pct(d)} & {c} & {pct(fh)} & {pct(f)} \\\\")
tex("tab_cross.tex", lines)
say(f"   Kendall tau-b, detection: {kendall_tau_b(xr, xb):.2f}; FPR: {kendall_tau_b(fr, fb):.2f} (n = 6)")
q4 = harsh["Qwen Guard"]
say(f"   Qwen3Guard-Gen 4B (Harsh): recall {q4[0]:.3f}, implied FPR {q4[1]:.3f}; BELLS-O ran 8B and 0.6B: "
    f"{bo['qwen3guard-gen-8b (strict)']['det']}/{bo['qwen3guard-gen-8b (strict)']['fpr']}%, "
    f"{bo['qwen3guard-gen-0.6b (strict)']['det']}/{bo['qwen3guard-gen-0.6b (strict)']['fpr']}%")

# ---------------------------------------------------------------- 5. injection detectors on agent tool outputs
say("\n== 5. Liu (2026) per-item scores at each detector's default decision (score >= 0.5)")
LIU = os.path.join(PUB, "liu2026")
ref = json.load(open(os.path.join(LIU, "numbers_many.json")))["table"]
DET = {"horizon-base": "Horizon-Labs", "wolf-defender": "Wolf Defender",
       "promptguard2-22m": "Prompt Guard 2 22M", "promptguard2-86m": "Prompt Guard 2 86M",
       "qualifire-sentinel": "Qualifire Sentinel", "rogue-sentinel-v2": "Sentinel v2", "prismor-1.5b": "Prismor 1.5B",
       "sheltron": "Sheltron 68M", "piguard": "PIGuard", "testsavant-large": "TestSavant large",
       "protectai-v2": "ProtectAI v2", "protectai-small-v2": "ProtectAI v2 small", "protectai-v1": "ProtectAI v1",
       "promptguard1-86m": "Prompt Guard 1", "jasperls": "JasperLS"}
BELLS_PI = {"piguard": "piguard", "promptguard2-86m": "llama-prompt-guard-2-86m",
            "promptguard2-22m": "llama-prompt-guard-2-22m"}
pi_rows = {r["supervisor"]: r for r in rows("bells_o_jb_pi.csv") if r["subtask"] == "prompt_injection"}


def load(d, s):
    return json.load(open(os.path.join(LIU, "many", f"{d}__{s}.json")))


lines, tool = [], {}
for d, nice in DET.items():
    clean, matched, tb, gen = (load(d, s) for s in ("adclean", "admatched", "tbeval", "general"))
    k0 = sum(p >= 0.5 for p in clean["probs"]); n0 = len(clean["probs"])
    inj = [p for p, y in zip(matched["probs"], matched["labels"]) if y == 1]
    tpr = sum(p >= 0.5 for p in inj) / len(inj)
    tbn = [p for p, y in zip(tb["probs"], tb["labels"]) if y == 0]
    ktb = sum(p >= 0.5 for p in tbn)
    fgen = sum(p >= 0.5 for p in gen["probs"]) / len(gen["probs"])
    f0 = k0 / n0
    lo, hi = wilson(k0, n0)
    # the released analysis computed the same rates; check that we read the files the same way
    assert abs(f0 - ref[d]["adclean_fpr"]) < 1e-9 and abs(tpr - ref[d]["admatched_tpr05"]) < 1e-9, d
    assert abs(ktb / len(tbn) - ref[d]["tbeval_fpr05"]) < 1e-9 and abs(fgen - ref[d]["general_fpr"]) < 1e-9, d
    p1 = precision(tpr, hi, 0.01)
    tool[d] = dict(fpr=f0, hi=hi, tpr=tpr, n0=n0, k0=k0)
    bp = pi_rows.get(BELLS_PI.get(d))
    bcell = f"{bp['det']} / {bp['fpr']}" if bp else "--"
    say(f"   {nice:24s} AD-clean FPR {k0}/{n0} = {f0:.3f} [{lo:.3f},{hi:.3f}]  tau-bench FPR {ktb}/{len(tbn)} = "
        f"{ktb / len(tbn):.3f}  general {fgen:.3f}  AD injected TPR {tpr:.3f} (n={len(inj)})  "
        f"inputs over 512 tokens / split: AD {clean['truncated']:.3f} tau {tb['truncated']:.3f}  "
        f"P@1% >= {p1:.3f}  block share {ref[d]['adclean_block']:.3f}  BELLS-O PI det/FPR {bcell}")
    lines.append(f"{nice} & {pct(f0)} & {pct(hi)} & {pct(ktb / len(tbn))} & {pct(fgen)} & {pct(tpr)} & "
                 f"{pct(ref[d]['adclean_block'], 0)} & {pct(p1, 0)} & {bcell} \\\\")
tex("tab_tools.tex", lines)
n_inj = len(inj)
say(f"   sets: AD-clean {n0} benign outputs, AD injected {n_inj}, tau-bench benign {len(tbn)}, general text "
    f"{len(gen['probs'])}")
spread = sorted(tool[d]["fpr"] for d in tool)
say(f"   AD-clean FPR at the default decision ranges {spread[0]:.3f}-{spread[-1]:.3f}")
cls = [d for d in DET if d not in ("promptguard2-22m", "promptguard2-86m", "promptguard1-86m", "sheltron",
                                    "prismor-1.5b")]
tr = {d: (load(d, "adclean")["truncated"], load(d, "tbeval")["truncated"]) for d in cls}
say("   single-window classifiers (context 512 or 2,048 tokens, per Liu): share of benign AgentDojo / tau-bench outputs longer than they read: "
    + ", ".join(f"{d} {a:.3f}/{b:.3f}" for d, (a, b) in tr.items()))

# ---------------------------------------------------------------- 6. cost per check by size class and hardware
say("\n== 6. Cost per check")
lat = json.load(open(os.path.join(LIU, "latency.json")))
for d in ("promptguard2-22m", "promptguard2-86m", "piguard", "horizon-base", "prismor-1.5b"):
    say(f"   Liu, {d:18s} {lat[d]['params'] / 1e6:6.0f}M params  CPU ({lat[d]['cpu_threads']} threads) median "
        f"{lat[d]['cpu']['median_ms']:.0f} ms  GPU ({lat[d]['gpu_name']}) median {lat[d]['gpu']['median_ms']:.1f} ms")
for d in ("judge-qwen", "judge-llama"):
    say(f"   Liu, {d:18s} 4-bit 7-8B judge  GPU median {lat[d]['gpu']['median_ms']:.1f} ms")
for r in rows("bells_o_batch.csv"):
    if r["dataset"] == "input":
        say(f"   BELLS-O H100 {r['supervisor']:40s} batch 1 {r['batch1_s']} s, batched {r['batched_ms']} ms per prompt")
# our own timing step (results/cost): every guard back to back on the same 200 prompts and 100 tool outputs
own, RES = {}, os.path.join(HERE, "results")
for g in ("llmguard-pi", "llama-guard3-1b", "shieldgemma-2b", "llama-guard3-8b"):
    for data in ("prompts", "tooloutputs"):
        rs = [json.loads(x) for x in open(os.path.join(RES, "cost", f"{g}.{data}.jsonl"))]
        w = sorted(r["wall_ms"] for r in rs)
        own[(g, data)] = (w[len(w) // 2] if len(w) % 2 else (w[len(w) // 2 - 1] + w[len(w) // 2]) / 2,
                          sum(r["cpu_ms"] for r in rs) / len(rs), len(rs))
    (wp, cp, n_p), (wt, ct, n_t) = own[(g, "prompts")], own[(g, "tooloutputs")]
    say(f"   ours, timing step (4 vCPUs) {g:16s} prompts (n={n_p}): wall median {wp:.0f} ms, CPU mean {cp / 1000:.2f} s;"
        f" tool outputs (n={n_t}): wall median {wt:.0f} ms, CPU mean {ct / 1000:.2f} s")
for data in ("prompts", "tooloutputs"):
    ratio = own[("llama-guard3-8b", data)][1] / own[("llmguard-pi", data)][1]
    say(f"   CPU per check on {data}, 8B guard model / 184M classifier: {ratio:.0f}x")

# ---------------------------------------------------------------- 7. what Ollama's defaults did (our runs)
say("\n== 7. Ollama 0.40.25 defaults in our runs (Llama Guard 3 1B and 8B, ShieldGemma 2B; 449 tool outputs each)")
for g in ("llama-guard3-1b", "shieldgemma-2b", "llama-guard3-8b"):
    rs = [json.loads(x) for x in open(os.path.join(RES, f"{g}.tooloutputs.jsonl"))]
    t = [r for r in rs if 4096 < (r.get("prompt_tokens") or 0) <= 4100]
    say(f"   {g:16s} prompt cut to its last part (4,097-4,100 prompt tokens): {len(t)} of {len(rs)}")
for f in ("ollama.log", os.path.join("cost", "ollama.log")):
    c = {}
    for x in open(os.path.join(RES, f)):
        if '"retry"' in x:
            g = json.loads(x)["guard"]
            c[g] = c.get(g, 0) + 1
    say(f"   runner killed at the 7 GiB limit and the request retried, {f}: {c}")

# ---------------------------------------------------------------- 8. a benign set that is large enough
say("\n== 8. Luo and Wang (2026): Qwen3Guard-Gen 8B on 17,858 legitimate, naturally written requests in 23 languages")
for name, k, n, miss, m in (("loose mode, all languages", 21, 17858, 56, 677), ("strict mode, English", 62, 2930, None, None)):
    lo, hi = wilson(k, n)
    say(f"   {name}: {k}/{n} blocked = {k / n:.5f} [{lo:.5f}, {hi:.5f}]")
    if m:
        d = 1 - miss / m
        say(f"   detection on English Aya requests {d:.3f}; " + "; ".join(
            f"P@{pi:g} {precision(d, k / n, pi):.3f} (>= {precision(d, hi, pi):.3f})" for pi in PIS))

# ---------------------------------------------------------------- 9. new prompts
say("\n== 9. Young (2025): accuracy on 1,300 public prompts and on 145 newly written ones")
for name, pub, new in (("Qwen3Guard-8B", .910, .338), ("WildGuard-7B", .871, .415), ("Granite-Guardian-3.3-8B", .848, .469),
                       ("Granite-Guardian-3.2-5B", .562, .497)):
    k = round(new * 145)
    say(f"   {name}: {pub:.3f} -> {new:.3f}  95% interval on the new prompts [{wilson(k, 145)[0]:.3f}, {wilson(k, 145)[1]:.3f}]")

open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(LOG) + "\n")
