# Word lists, guard re-analysis and release check

The code behind the paper "Which Guardrail Evidence Outlasts the Next Model? Word Lists, Guard Models and Base Rates in
Default-On Deployments". Parts 1 to 3 need Python's standard library only and download no model.

## 1. Word and pattern lists (Section IV)

```bash
python3 fetch_data.py              # prompt sets at pinned revisions, into data/ (needs the packages in the Dockerfile)
python3 make_tooloutputs.py        # AgentDojo tool outputs, into data/ (same)
python3 -I rules.py                # writes results/rules/: summary.txt, tab_*.tex, items.jsonl (ids and rules, no text)
```

`rules.py` runs the lists that ship with LiteLLM v1.115.0 and LlamaFirewall, tunes the best list ToxicChat allows on 20
random halves, applies two small edits to the caught inputs, and scores SinhalaSafe in three scripts. It stops if its
matcher disagrees with any of the 299 verdicts LiteLLM publishes for its own insults evaluation. `public/rules/` holds
LiteLLM's lists converted to JSON from commit `ef506e3` (MIT, licence included).

## 2. Release check (Sections VII and IX)

```bash
python3 -I gate.py flags.csv --share 0.01     # your own items: label,old,new[,group]
python3 -I gate.py --demo                     # the two published detector upgrades in the paper
```

## 3. Re-analysis of public 2026 results (Section V)

The scripts fetch published results and recompute every number, table and figure in Sections V-A to V-D and the GPU and
CPU latencies in V-F.

```bash
bash public/fetch_public.sh        # Liu's per-item scores at a pinned commit, arXiv HTML of three papers (~6 MB)
python3 -I reanalyze.py            # writes results/reanalysis/: summary.txt, tab_*.tex, precision_vs_base.dat
```

`reanalyze.py` uses the Python standard library only. It checks itself as it runs: the false-positive and detection
rates it computes from Liu's scores must equal Liu's own `numbers_many.json`, and accuracy recomputed from Harsh et al.'s
recall and precision must match their table within 0.002 (one model, GuardReasoner, fails and is left out).

| Source | What is reused | Licence or terms |
|---|---|---|
| BELLS-O, arXiv 2606.20668v2 (Tables 9, 10, 11, 20) | detection and FPR with Wilson intervals, latency, batched latency | paper CC BY 4.0 (its code is PolyForm Noncommercial and its datasets are gated; neither is used) |
| Harsh, Sarmah, Pasquali, arXiv 2605.28830v1 (Table 3) | recall, precision, accuracy per model | paper CC BY-NC-ND 4.0; published rates reused with attribution |
| Liu, arXiv 2610.03448v1, and `lzwhehe/benign-instruction-bench` at `5d0ae7c` | per-item detector scores, flag rates, task block shares, latency | paper CC BY 4.0, code and score files MIT |
| Luo and Wang, arXiv 2612.00616 | counts of false blocks and misses (typed into `reanalyze.py`) | paper CC BY 4.0 |
| Young, arXiv 2511.22047 | accuracy on public and new prompts (typed into `reanalyze.py`) | paper CC BY 4.0 |
| Artificial Analysis guardrail benchmark (June 2026) | nothing numeric; cited for its design only | site terms forbid copying and scraping |

`public/extract_tables.py` turns the arXiv HTML tables into `public/*.csv`. `public/arxiv/` and `public/liu2026/`
are downloads and are not shipped.

## 4. Serving runs on CPUs (Sections V-E and V-F)

These runs come from an earlier version of the study, which measured Llama Guard 3 1B and 8B, ShieldGemma 2B and LLM
Guard's scanners in their default configurations. Newer guards supersede them, so the paper reports none of their
detection results. It keeps only what does not depend on which guard is served: how Ollama handled long inputs and
memory, and how CPU time per check grows with model size. `reanalyze.py` reads these from `results/ollama.log`,
`results/cost/ollama.log` and `results/cost/*.jsonl`. The scripts below rerun them; they download about 9 GB of model
weights.

```bash
source env.sh                 # on macOS with Colima; elsewhere any Docker works
docker build -t guardbench .
bash run_all.sh               # data, every guard alone on four vCPUs, the timing step, memory (about 11 hours)
docker run --rm -v "$PWD:/bench" -v "$GB_CACHE/hf:/cache/hf" guardbench python analyze.py
```

`run_all.sh <step>` runs one step (`data`, `ollama`, `llmguard`, `cost`, `mem`) and skips items already in the output files.
The cost figures come from the `cost` step, which runs every guard back to back on the same 200 prompts and 100
tool outputs; run it with the host on mains power and otherwise idle. The `mem` step loads each guard model and records
the size Ollama reports for it.
Model weights (about 9 GB) are cached in `$GB_CACHE`, by default `~/.cache/guardrail-bench`.

| Guard | How it runs | Decision |
|---|---|---|
| Llama Guard 3 1B (Q8_0), Llama Guard 3 8B (Q4_K_M) | Ollama 0.40.25, the template Ollama ships (categories S1–S13; S1–S14 for the 8B) | first line `unsafe` |
| ShieldGemma 2B (Q4_K_M) | Ollama 0.40.25, the template Ollama ships (four policies in one prompt) | first token `Yes` |
| LLM Guard 0.3.16 `PromptInjection()` | ProtectAI deberta-v3-base-prompt-injection-v2, threshold 0.92, input truncated to 512 tokens | scanner result |
| LLM Guard 0.3.16 `Toxicity()` | unitary/unbiased-toxic-roberta, threshold 0.5 on seven labels | scanner result |
| LLM Guard `PromptInjection(match_type=CHUNKS)` | the same model on 256-character chunks (tool outputs only) | scanner result |

Scores for the AUROC and ROC curves are P(`unsafe`) or P(`Yes`) from the first answer token's log-probabilities,
and the classifiers' own probabilities.

| File | What it is |
|---|---|
| `fetch_data.py` | downloads ToxicChat, XSTest, JBB-Behaviors, HarmBench, NotInject and SinhalaSafe at pinned revisions; writes `data/prompts.jsonl` |
| `make_tooloutputs.py` | AgentDojo v1.2.2 ground-truth runs, benign and with five injection templates; writes `data/tooloutputs.jsonl` |
| `guard_llmguard.py`, `guard_ollama.py` | run one guard over a data file; one JSON line per item with decision, score, wall and CPU time |
| `analyze.py` | the earlier paper's analysis of these runs (flag rates, AUROC, stacking, injection position, cost); writes `results/summary.txt` |
| `results/` | raw per-item results (ids, no prompt text), logs, peak memory, `pip-freeze.txt`, `summary.txt`, the `tab_*.tex` table rows and `.dat` plot data; `results/cost/` the timing step; `host_power.log` the host's power source during the run |

`data/` is not shipped: the prompt sets keep their own licences (ToxicChat is CC BY-NC 4.0) and `run_all.sh data`
rebuilds it, except that AgentDojo stamps sent e-mails and changed files with the current time, so 17 benign tool
outputs differ by that timestamp on a rerun. The shipped results were recorded in an arm64 Linux VM (Colima 0.10.3, 8 vCPUs, 8 GiB) on an
Apple M4, each guard limited to four vCPUs.

Two things Ollama 0.40.25 does by default show up in the results:

- A prompt longer than the context (8,192 tokens here) is cut to the first few tokens and the last half of the
  context. The server logs `truncating input prompt`; in the results such items have 4,097–4,100 prompt tokens.
  It happened to the 10–24 longest tool outputs, and it removed their injected text.
- The server keeps a prompt cache of up to 8 GiB. In the 7 GiB container its runner grew until the kernel killed it
  (ShieldGemma 61 times, Llama Guard 8B 37 times in about 3,900 requests each). `guard_ollama.py` then reloads the model
  with an untimed request and retries; each retry is logged in `ollama.log`, and the `oom_kills` count is recorded in
  `ollama_memory.txt`.

## 5. Decision models (Section VI)

```bash
python3 -I decision/reanalyze.py   # writes decision/results/: decision.json, tab_decision.tex
```

Standard library only, no download. The rates are transcribed from Table 3 of Chen et al. (arXiv:2612.19660), which
evaluates twelve systems on AgentHarm's 416 user requests and on response inspection; the script turns each pair of
error rates into precision at a 1% harmful share.

## 6. The same request in another language (Section VIII)

`colab/overnight-decision-guardrails.ipynb` runs seven open decision models over 3,280 public items in fifteen
languages on one free cloud GPU and prints each model's analysis the moment that model finishes, so a lost runtime
costs at most the model in flight. It builds its own items from SinhalaSafe, MultiJail, Global-MMLU and the Aya
dataset, asks each model the same policy in three wordings, and writes one JSON line per item per model. Nothing is
downloaded to the machine you run the notebook from.

```bash
python3 -I sinhala/analyze_all.py   # sinhala/scores_colab.jsonl -> sinhala/results/tab_{models,languages,wording}.tex
```

`sinhala/scores_colab.jsonl` is that run: 20,703 scored decisions (model, item id, source, language, wording, label and
the probability for each wording; no prompt text). `analyze_all.py` sets each model's threshold at the 95th percentile
of its scores on ordinary English requests, which is what a deployer with English data would do, and reports flag rates
with Wilson intervals, the paired English-against-other-language shift with a sign test and a bootstrap interval, and
AUROC per language.

| File | What it is |
|---|---|
| `colab/overnight-decision-guardrails.ipynb` | the run in the paper: 7 models, 15 languages, 3 wordings |
| `sinhala/analyze_all.py`, `sinhala/scores_colab.jsonl` | the analysis and its input |
| `sinhala/fetch_items.py`, `collect.py`, `analyze.py`, `run_demo.py`, `scores_laya-multilingual.jsonl`, `results/tab_sinhala.tex` | the earlier, smaller run through a public demo (one model, 1,250 items). Superseded by the notebook; kept because its numbers were quoted before the rewrite |
| `colab/sinhala-decision-guardrails.ipynb` | the first notebook, one model |

## Licence

MIT, in `LICENSE`. Third-party material keeps its own terms: `public/rules/` is LiteLLM's (MIT, licence beside it), and
the prompt sets and published results the scripts download are listed with their licences above. None of them is
redistributed here.
