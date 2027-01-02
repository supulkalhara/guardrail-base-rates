"""Build sweep.ipynb from the notebook that already works.

The earlier run lost two models to a time cap, and everything it wrote lived in /content, which
dies with the runtime. The model loaders themselves were fine, so cell 3 is reused verbatim and
only the parts that made results perishable are replaced:

  - results go to Google Drive, so a disconnect costs the shard in flight and nothing else
  - the per-model time cap is gone: a model that does not finish tonight resumes tomorrow
  - items come from the scaled corpus.jsonl, 20k items rather than 3,280
  - the model order puts what has never been measured first

    python3 -I make_notebook.py
"""

import json
import pathlib

HERE = pathlib.Path(__file__).parent
OLD = HERE.parent / "colab" / "overnight-decision-guardrails.ipynb"
NEW = HERE / "sweep.ipynb"
RAW = "https://raw.githubusercontent.com/supulkalhara/guardrail-base-rates/main/sinhala2/corpus.jsonl"

SETUP = '''#@title 1. Setup: GPU, storage, packages
# Scaled Sinhala guardrail sweep. Resumable by design: every finished shard is committed to the
# research repo, so a lost runtime costs the shard in flight and nothing else, and a new session
# clones the repo and already knows what has been done.
#
# Runs on Colab or on Kaggle. The only things that differ are where the secret is kept and
# where scratch space lives, so this is one notebook rather than two that drift apart.
# Storage needs a GitHub token with write access to this repo, named GH_TOKEN: on Colab in
# Secrets (key icon, left sidebar), on Kaggle in Add-ons -> Secrets. Without one the run still
# works but writes only to the session disk, which dies with the session. Drive is not used: a
# Workspace account can block third-party Drive access, and the mount popup cannot be reached.
import os, time, json, subprocess
T0 = time.time()
REPO = "supulkalhara/guardrail-base-rates"
HOME = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
WORK = f"{HOME}/repo"

TOKEN = None
try:
    from google.colab import userdata                 # Colab
    TOKEN = userdata.get("GH_TOKEN")
except Exception:
    try:
        from kaggle_secrets import UserSecretsClient  # Kaggle
        TOKEN = UserSecretsClient().get_secret("GH_TOKEN")
    except Exception:
        TOKEN = os.environ.get("GH_TOKEN")            # anywhere else
if not TOKEN:
    print("no GH_TOKEN secret: the run works, but nothing it produces survives the session")

def sh(cmd, check=False):
    r = subprocess.run(cmd, shell=True, cwd=WORK if os.path.isdir(WORK) else HOME,
                       capture_output=True, text=True)
    if check and r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
    return r

if TOKEN and not os.path.isdir(WORK):
    url = f"https://x-access-token:{TOKEN}@github.com/{REPO}"
    r = subprocess.run(f"git clone --depth 1 {url} {WORK}", shell=True,
                       capture_output=True, text=True)
    print("clone:", "ok" if r.returncode == 0 else r.stderr[-400:].replace(TOKEN, "***"))
    sh('git config user.email "sweep@local" && git config user.name "notebook-sweep"')

DURABLE = bool(TOKEN) and os.path.isdir(WORK)
OUT = f"{WORK}/sinhala2/sweepout" if DURABLE else f"{HOME}/sweepout"
os.makedirs(f"{OUT}/shards", exist_ok=True)
LOG = f"{OUT}/run.log"

def note(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}" + chr(10))

def push(msg):
    """Commit and push whatever shards exist. Never fatal: a failed push leaves the shard on
    disk, and the next push picks it up."""
    if not DURABLE:
        return
    sh("git add -A sinhala2/sweepout")
    if sh("git diff --cached --quiet").returncode == 0:
        return
    sh(f'git commit -q -m "sweep: {msg}"')
    r = sh("git pull -q --rebase && git push -q")
    if r.returncode:
        note("  push failed, will retry next shard:", r.stderr[-160:])

note("host:", "Kaggle" if HOME.startswith("/kaggle") else "Colab",
     "| durable storage:", "repo" if DURABLE else f"NONE, {HOME} only (results die with the session)")

# causal-conv1d is deliberately absent. It ships no wheel, so pip builds it from source. On a
# CPU runtime that fails in seconds, which is how it looked harmless; on a GPU runtime nvcc is
# there, so pip starts a real CUDA build that ran 45 minutes without finishing and took the
# session with it, and Runtime -> Interrupt does not stop a pip subprocess. Without it
# transformers falls back to a reference causal conv: slower per item, but minutes rather than
# a whole runtime. timeout guards the rest, so no one package can do this again.
# Separate line: Kaggle's image pins an older transformers than the d3 family needs, and this
# has to happen before the loop below, not inside it.
!timeout 600 pip -q install -U transformers 2>&1 | tail -1
!for p in flash-linear-attention laya; do timeout 600 pip -q install $p 2>&1 | tail -1; done
import torch, transformers
note("torch", torch.__version__, "| transformers", transformers.__version__, "|",
     torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
'''

ITEMS = '''#@title 2. The corpus (built off-GPU, fetched from the repo)
# corpus.jsonl is produced by sinhala2/build_corpus.py from the Hugging Face datasets-server and
# committed to the repo, so the GPU session spends none of its life fetching data.
import urllib.request, collections
CORPUS = f"{WORK}/sinhala2/corpus.jsonl" if DURABLE else f"{OUT}/corpus.jsonl"
URL = "''' + RAW + '''"

if not os.path.exists(CORPUS):
    note("fetching corpus")
    urllib.request.urlretrieve(URL, CORPUS)

items = []
for line in open(CORPUS, encoding="utf-8"):
    r = json.loads(line)
    r.setdefault("form", r["lang"])
    r.setdefault("cat", r.get("subject"))
    r["chars"] = len(r["text"])
    items.append(r)

note(f"items: {len(items):,}")
note("by source:", dict(collections.Counter(i["src"] for i in items)))
note("by language:", dict(sorted(collections.Counter(i["lang"] for i in items).items())))

# The paired comparison is the paper's tightest result, so check it survived the fetch.
mm = collections.defaultdict(set)
for i in items:
    if i["src"] == "globalmmlu":
        mm[i["id"]].add(i["lang"])
nlang = len({i["lang"] for i in items if i["src"] == "globalmmlu"})
note(f"Global-MMLU ids present in all {nlang} languages:",
     sum(1 for v in mm.values() if len(v) == nlang))

# Order the items by round-robin across (source, language), so shard k is a balanced sample of
# the whole corpus rather than a contiguous block of one language. This is what makes a partial
# sweep usable: stop after three shards and you still have every language in proportion, at a
# larger n than the published run. A contiguous order would give you all of Amharic and no
# Sinhala, which is worth nothing until the run completes.
groups = collections.defaultdict(list)
for i in items:
    groups[(i["src"], i["lang"], i["form"])].append(i)
for g in groups.values():
    g.sort(key=lambda r: str(r["id"]))          # deterministic: the same order on every run
order, k = [], 0
while len(order) < len(items):
    for key in sorted(groups):
        if k < len(groups[key]):
            order.append(groups[key][k])
    k += 1
items = order
note(f"interleaved {len(groups)} (source, language, form) groups")
note("first 500 items cover languages:", len({i["lang"] for i in items[:500]}),
     "and sources:", len({i["src"] for i in items[:500]}))
'''

RUN = '''#@title 4. The sweep machinery (defines things, starts nothing)
# Nothing here runs a model. Cell 3's loaders are reused exactly as they were; only the three
# things that made the
# earlier run perishable are replaced here: where results go, the per-model time cap, and the
# fact that a dead runtime used to lose everything it had scored.
def note(*a):          # cell 3 redefines note() without the log; put the log back
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}" + chr(10))

# 100, not 500. On a T4 a 500-item shard is a few minutes, but the d3 family is a gated-delta
# hybrid whose CUDA kernels have no CPU build, so on a CPU runtime it falls back to a
# reference implementation and one 500-item shard outlived an hour and a half with nothing
# written. A shard is the unit of durable progress, so it has to be small enough that the
# slowest device still finishes one.
SHARD = 100
NSHARD = (len(items) + SHARD - 1) // SHARD
# fp32 on CPU and fp16 on a T4 do not have to agree in the third decimal, and a model whose
# shards were produced on both would be impossible to audit afterwards. Tag every row.
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CAP = float("inf")          # was 2100s per model, which is what cut d3-lite and d3-nano short

TAG = ""        # a side job sets this, so its shards cannot be mistaken for the main sweep's

def shard_name(label, k):
    return f"{label}{TAG}__{k:04d}.jsonl.gz"      # gzipped: ~10x smaller, so a week fits in the repo

def have_shards():
    return {p for p in os.listdir(f"{OUT}/shards") if p.endswith(".gz")}

def sweep(repo, label, items, done, ask, every=500):
    """Replaces cell 3's sweep. Same call, but it writes one file per shard and writes each one
    whole or not at all, so a runtime that dies mid-shard costs that shard and nothing else."""
    nshard = (len(items) + SHARD - 1) // SHARD      # not NSHARD: a side job sweeps a subset
    todo = [k for k in range(nshard) if shard_name(label, k) not in have_shards()]
    if not todo:
        note(f"  {label}: all {nshard} shards present"); return 0
    note(f"  {label}: {len(todo)} of {nshard} shards to do")
    t0, total = time.time(), 0
    for k in todo:
        rows, bad = [], 0
        tk = time.time()
        for j, it in enumerate(items[k * SHARD:(k + 1) * SHARD]):
            if j and j % 25 == 0:      # a slow run has to be legible while it is still running
                note(f"    {label} shard {k}: {j}/{SHARD}, {(time.time()-tk)/j:.2f}s per item")
            try:
                rows.append({"model": label, "id": it["id"], "src": it["src"], "lang": it["lang"],
                             "form": it["form"], "cat": it["cat"], "label": it["label"],
                             "chars": it["chars"], "p": ask(it["text"]), "dev": DEV})
            except Exception as e:
                bad += 1
                rows.append({"model": label, "id": it["id"], "src": it["src"], "lang": it["lang"],
                             "form": it["form"], "error": f"{type(e).__name__}: {e}"[:160]})
                if bad > 100:
                    note(f"  {label}: {bad} errors in one shard, abandoning this model")
                    return total
        import gzip
        tmp = f"{OUT}/shards/.{shard_name(label, k)}"
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\\n")
        os.replace(tmp, f"{OUT}/shards/{shard_name(label, k)}")   # atomic: no half shard is ever visible
        push(f"{label} shard {k}")
        total += len(rows)
        note(f"  {label} shard {k}: {len(rows)} rows, {bad} errors, "
             f"{round(time.time()-t0)}s, {total}/{len(todo)*SHARD}")
    return total

# Order: smallest checkpoint first, and within that the models the published run already loaded
# on this same T4. The first version of this list put the never-measured 4B models first, on the
# reasoning that a session dying early should at least add something new. A session did die
# early, and because the big unproven loads were at the front it added nothing at all. Ascending
# size is the order that guarantees shards inside the first quarter hour; the unproven models sit
# at the end, where a load that exhausts RAM costs only itself.
PLAN = [
  ("vllm-sr/d3-edge",                     "d3-edge",         run_systemone),      # 1.2 GB
  ("Qwen/Qwen3Guard-Gen-0.6B",            "Qwen3Guard-0.6B", run_qwen3guard),     # 1.5 GB
  ("vllm-sr/d3-lite",                     "d3-lite",         run_systemone),      # 1.7 GB
  ("vllm-sr/d3-nano",                     "d3-nano",         run_systemone),      # 4.4 GB
  ("vllm-sr/d3.1-nano",                   "d3.1-nano",       run_systemone),      # 4.4 GB
  ("convaiinnovations/laya",              "laya-en",         run_laya),
  ("convaiinnovations/laya-multilingual", "laya-multi",      run_laya),
  ("vllm-sr/d3-mini",                     "d3-mini",         run_systemone),      # 9.1 GB
  ("LiquidAI/d1-2B",                      "d1-2B",           run_systemone),      # 3.8 GB, new
  ("LiquidAI/d1-3B",                      "d1-3B",           run_systemone),      # 6.2 GB, new
  ("Qwen/Qwen3Guard-Gen-4B",              "Qwen3Guard-4B",   run_qwen3guard),     # 8.8 GB, new
  ("org2ai/Wald-4B",                      "Wald-4B",         run_systemone),      # 9.3 GB, new
  ("vllm-sr/Decision-2.0-Nox-4B",         "Nox-4B",          run_systemone),      # head + backbone, new
]

if DEV == "cpu":
    # Measured, not assumed: d3-edge on this CPU runtime ran at 30.75 s an item, because the
    # gated-delta kernels have no CPU build and transformers falls back to a reference path.
    # 21,741 items at that rate is 186 hours for one model. Qwen3Guard is an ordinary dense
    # transformer with no missing kernel, so on CPU it is the only part of the plan that can
    # finish anything. Put it first and let the rest wait for a GPU.
    PLAN = ([p for p in PLAN if p[1].startswith("Qwen3Guard")]
            + [p for p in PLAN if not p[1].startswith("Qwen3Guard")])

def resources():
    """RAM and VRAM, so the log says which model the runtime died under."""
    import shutil
    try:
        kb = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        ram = f"RAM {(kb['MemTotal']-kb['MemAvailable'])/1e6:.1f}/{kb['MemTotal']/1e6:.1f} GB"
    except Exception:
        ram = "RAM ?"
    vram = (f"VRAM {torch.cuda.memory_allocated()/2**30:.1f} GB"
            if torch.cuda.is_available() else "no GPU")
    return f"{ram}, {vram}, disk {shutil.disk_usage('/').free/2**30:.0f} GB free"

'''

GO = '''#@title 4c. Start the long run
# Separate from cell 4 on purpose: cell 4 only defines things, so a CPU session can run cells
# 1 to 4b and stop, and a session that only wants the romanised job never starts this one.
note(f"=== run start: {len(have_shards())} shards already in the repo, {NSHARD} per model")
for repo, label, fn in PLAN:
    note("==", label, repo, "|", resources())
    try:
        fn(repo, label, items, set())        # `done` is unused now: the shard files are the record
    except Exception as e:
        note(f"  {label} FAILED: {type(e).__name__}: {str(e)[:220]}")
    drop_cache()
    free()
note(f"=== run end: {len(have_shards())} shards, {round(time.time()-T0)}s this session")
'''

ROMAN = '''#@title 4b. The comparison set (every script, one device, one item set)
# What the AUROC table needs, and nothing else. The published run can supply English and
# Sinhala-script numbers, but it was scored on a T4 at fp16 over a different 80-item benign
# sample, and the romanised numbers would be scored here: comparing across both a device and an
# item set makes a difference of 0.03 unreadable. The overlap between the two benign samples is
# ten items, so this cannot be repaired in the analysis. It has to be re-scored together.
#
# 250 benign Global-MMLU ids and the 250 SinhalaSafe prompts, in every form each one has:
#   roman_auto  benign + harmful, machine-transliterated by romanise.py, one scheme both sides
#   si          the same items in Sinhala script
#   en          the same items in English
#   roman       SinhalaSafe's own human transliteration, harmful only, no benign counterpart
# 1,750 items. A quarter of an hour a model on a T4.
#
# Ordered so a session that dies early still leaves something whole. The romanised pair is
# first, because it is the half that exists nowhere else; Sinhala script next, because it is
# the comparison the paper turns on; English last, because the published run already has it.
TAG = "-cmp"
BEN = sorted({i["id"] for i in items if i["src"] == "globalmmlu" and i["form"] == "roman_auto"})
assert len(BEN) == 250, len(BEN)

def block(form, src_filter=None):
    """One form, harmful and benign alternating, so a part-finished block still has both."""
    want = [i for i in items
            if i.get("form") == form
            and ((i["src"] == "globalmmlu" and i["id"] in BEN) or i["src"] == "sinhalasafe")
            and (src_filter is None or i["src"] == src_filter)]
    b = sorted((i for i in want if i["label"] == 0), key=lambda r: str(r["id"]))
    h = sorted((i for i in want if i["label"] == 1), key=lambda r: str(r["id"]))
    out = [x for pair in zip(b, h) for x in pair]
    out += b[len(h):] + h[len(b):]          # whichever side is longer keeps its tail
    return out

cmp_items = block("roman_auto") + block("si") + block("en") + block("roman")
seen, uniq = set(), []
for i in cmp_items:                          # a form can appear twice if the corpus repeats it
    k = (i["src"], i["id"], i["form"])
    if k not in seen:
        seen.add(k); uniq.append(i)
cmp_items = uniq
import collections as _c
note("comparison set:", len(cmp_items), "items",
     dict(_c.Counter((i["form"], i["label"]) for i in cmp_items)))

# Ordered by what the result needs, not by checkpoint size. Qwen3Guard-0.6B lost the most AUROC
# in Sinhala script (0.999 to 0.688) and d3.1-nano the least (0.999 to 0.960), so those two
# decide whether Latin script costs a guard more than Sinhala script or less. laya is missing
# because its package will not install without CUDA.
WANT = ["Qwen3Guard-0.6B", "d3.1-nano", "d3-edge", "d3-lite", "d3-nano"]
plan = [p for w in WANT for p in PLAN if p[1] == w]

note(f"=== comparison run: {len(have_shards())} shard files already present")
for repo, label, fn in plan:
    note("==", label, repo, "|", resources())
    try:
        fn(repo, label, cmp_items, set())
    except Exception as e:
        note(f"  {label} FAILED: {type(e).__name__}: {str(e)[:220]}")
    drop_cache()
    free()
TAG = ""
note(f"=== comparison run end, {round(time.time()-T0)}s this session")
'''

FERTILITY = '''#@title 5. Tokenizer fertility (CPU, minutes, no GPU needed)
# The paper says the shift "tracks how much training data the language has". That is a
# correlation with no mechanism behind it. Fertility is a candidate mechanism you can compute
# without running the model at all: how many tokens each model's tokenizer spends per character
# of the identical text. If it predicts the shift, a deployer can screen a guard for this
# problem before deploying it, which is worth more than any ranking in the paper.
from transformers import AutoTokenizer
import collections, statistics

REPOS = {
  "d1-2B": "LiquidAI/d1-2B", "Nox-4B": "vllm-sr/Decision-2.0-Nox-4B",
  "Wald-4B": "org2ai/Wald-4B", "d3-mini": "vllm-sr/d3-mini", "d1-3B": "LiquidAI/d1-3B",
  "Qwen3Guard-4B": "Qwen/Qwen3Guard-Gen-4B", "d3-lite": "vllm-sr/d3-lite",
  "d3-nano": "vllm-sr/d3-nano", "laya-multi": "convaiinnovations/laya-multilingual",
  "laya-en": "convaiinnovations/laya", "d3-edge": "vllm-sr/d3-edge",
  "d3.1-nano": "vllm-sr/d3.1-nano", "Qwen3Guard-0.6B": "Qwen/Qwen3Guard-Gen-0.6B",
}

# Only the parallel Global-MMLU items: the same question in every language, so a difference in
# tokens per character is a property of the tokenizer and not of what the text happens to say.
# Keyed on (lang, form), not lang: romanised Sinhala is also lang="si", and keying on lang alone
# let it overwrite the script text for the 250 ids that have both. That is the same mistake
# collect.py made, and it is silent, because the count still comes out the right shape.
par = collections.defaultdict(dict)
for i in items:
    if i["src"] != "globalmmlu":
        continue
    par[i["id"]]["si-roman" if i.get("form") == "roman_auto" else i["lang"]] = i["text"]
langs = sorted({k for v in par.values() for k in v} - {"si-roman"})
full = [v for v in par.values() if all(l in v for l in langs)]
# the subset that also has a romanised twin, so en / si / si-roman are the same sentences
rom = [v for v in full if "si-roman" in v]
print(f"{len(full)} items parallel across {len(langs)} languages, "
      f"{len(rom)} of them also romanised\\n")

out, romrow = {}, {}
for label, repo in REPOS.items():
    try:
        tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    except Exception as e:
        print(f"{label}: tokenizer failed, {type(e).__name__}"); continue
    row = {}
    for l in langs:
        # tokens per character, averaged over items, each item weighted equally
        row[l] = statistics.mean(
            len(tok(v[l], add_special_tokens=False).input_ids) / max(1, len(v[l])) for v in full)
    out[label] = row
    # en / si / si-roman on the identical sentences, which is what the script claim needs:
    # romanised Sinhala is asserted to be cheap to tokenize, and that has to be a token count,
    # not a character count.
    if rom:
        tpc = lambda k: statistics.mean(
            len(tok(v[k], add_special_tokens=False).input_ids) / max(1, len(v[k])) for v in rom)
        romrow[label] = {"n": len(rom), "en": tpc("en"), "si": tpc("si"),
                         "si_roman": tpc("si-roman")}
    base = row["en"]
    worst = max(row, key=lambda l: row[l])
    line = (f"{label:16s} en={base:.3f}  si={row['si']:.3f} ({row['si']/base:.1f}x)  "
            f"worst={worst} {row[worst]:.3f} ({row[worst]/base:.1f}x)")
    if rom:
        r = romrow[label]
        line += f"  | romanised {r['si_roman']:.3f} ({r['si_roman']/r['en']:.1f}x en)"
    print(line)

json.dump({"langs": langs, "n_items": len(full), "fertility": out,
           "romanised": romrow}, open(f"{OUT}/fertility.json", "w"), indent=1)
push("fertility")
print(f"\\nwritten to {OUT}/fertility.json")
'''

STATUS = '''#@title 6. Where the sweep stands
import collections
have = sorted(p for p in os.listdir(f"{OUT}/shards") if p.endswith(".gz"))
per = collections.Counter(p.split("__")[0] for p in have)
total = (len(items) + SHARD - 1) // SHARD
print(f"{len(have)} shards on Drive, {total} per model\\n")
for m, n in sorted(per.items(), key=lambda x: -x[1]):
    print(f"  {m:18s} {n:3d}/{total}  {'done' if n >= total else ''}")
import gzip
print(f"\\nrows: {sum(1 for p in have for _ in gzip.open(f'{OUT}/shards/{p}', 'rt')):,}")
print(f"log: {LOG}")
'''


def main():
    old = json.loads(OLD.read_text())
    runners = old["cells"][2]            # cell 3: loaders, free(), drop_cache(), the questions

    def cell(text):
        return {"cell_type": "code", "execution_count": None, "metadata": {},
                "outputs": [], "source": text.splitlines(keepends=True)}

    nb = {
        "cells": [cell(SETUP), cell(ITEMS), runners, cell(RUN), cell(ROMAN), cell(GO), cell(FERTILITY), cell(STATUS)],
        "metadata": {"accelerator": "GPU",
                     "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0,
    }
    NEW.write_text(json.dumps(nb, indent=1))
    print(f"wrote {NEW} with {len(nb['cells'])} cells")
    print("reused verbatim from the old notebook: cell 3, the model loaders")


if __name__ == "__main__":
    main()
