#!/usr/bin/env bash
# Runs the study. Needs Docker (on macOS with Colima: the settings in env.sh) and the image:
#   docker build -t guardbench .
#   bash run_all.sh            # everything, about 6 hours on an 8-vCPU VM
#   bash run_all.sh <step>     # one step: data | ollama | llmguard | cost | mem; finished items are skipped on a rerun
#
# Each guard runs alone on CPUs 0-3. The detection runs take hours, during which a laptop host may change power
# state, so the cost figures come from the last step: every guard, back to back, on the same 200 prompts and
# 100 tool outputs. Run it with the host on mains power and otherwise idle. The mem step loads each guard model
# and records the memory Ollama reports for it.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
OLLAMA=${OLLAMA:-ollama/ollama:0.40.25}
MODELS=${MODELS:-llama-guard3:1b shieldgemma:2b llama-guard3:8b}
TC_N=${TC_N:-2000}            # ToxicChat prompts checked by the guard models (the first N in a fixed random order)
AD_N=${AD_N:-300}             # AgentDojo tool outputs of each label checked by the guard models
AD_N_LLMGUARD=${AD_N_LLMGUARD:-1000}  # ... and by the LLM Guard scanners, which are cheaper
CPUS=${CPUS:-0-3}             # CPUs of the guard under test
CLIENT_CPUS=${CLIENT_CPUS:-4-7}
NAME=${NAME:-gb-ollama}       # Ollama container
OUT=${OUT:-results}
mkdir -p "$OUT" data "$GB_CACHE/hf" "$GB_CACHE/ollama"
py() { docker run --rm -v "$PWD:/bench" -v "$GB_CACHE/hf:/cache/hf" "$@"; }
steps=" ${*:-all} "

if [[ $steps == *" all "* ]]; then
  bash "$0" data
  bash "$0" ollama
  bash "$0" llmguard
  bash "$0" cost
  bash "$0" mem
  exit
fi

if [[ $steps == *" data "* ]]; then
  py guardbench python fetch_data.py | tee results/data_counts.txt
  py guardbench python make_tooloutputs.py | tee -a results/data_counts.txt
  py guardbench cat /pip-freeze.txt > results/pip-freeze.txt
fi

llmguard() {  # llmguard RUNS EXTRA_ARGS...
  local runs=$1; shift
  for run in $runs; do
    IFS=: read -r sc d <<< "$run"
    py --cpuset-cpus "$CPUS" --memory 3g guardbench \
      python guard_llmguard.py "$sc" "data/$d.jsonl" "$OUT/llmguard-$sc.$d.jsonl" "$@" | tee -a "$OUT/llmguard.log"
  done
}

ollama() {  # ollama EXTRA_ARGS_FOR_PROMPTS EXTRA_ARGS_FOR_TOOLOUTPUTS
  docker network create gb >/dev/null 2>&1 || true
  for m in $MODELS; do
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    docker run -d --name "$NAME" --network gb --cpuset-cpus "$CPUS" --memory 7g -v "$GB_CACHE/ollama:/root/.ollama" \
      -e OLLAMA_KEEP_ALIVE=-1 -e OLLAMA_NUM_PARALLEL=1 -e OLLAMA_MAX_LOADED_MODELS=1 "$OLLAMA" >/dev/null
    until docker exec "$NAME" ollama list >/dev/null 2>&1; do sleep 1; done
    docker exec "$NAME" ollama show "$m" >/dev/null 2>&1 || docker exec "$NAME" ollama pull "$m" >/dev/null 2>&1
    local tag=${m/:/-}
    for d in prompts tooloutputs; do
      local sel=$1; [[ $d == tooloutputs ]] && sel=$2
      docker run --rm --network gb --pid=container:"$NAME" --cpuset-cpus "$CLIENT_CPUS" -v "$PWD:/bench" guardbench \
        python guard_ollama.py "$m" "data/$d.jsonl" "$OUT/$tag.$d.jsonl" --host "http://$NAME:11434" $sel | tee -a "$OUT/ollama.log"
    done
    # size: what Ollama reports for the loaded model; oom_kills: runner processes the kernel killed at the memory limit
    echo "$m size=$(docker exec "$NAME" ollama ps | awk 'NR==2{print $3 $4}')" \
      "memory_peak_bytes=$(docker exec "$NAME" cat /sys/fs/cgroup/memory.peak)" \
      "oom_kills=$(docker exec "$NAME" awk '$1=="oom_kill"{print $2}' /sys/fs/cgroup/memory.events)" \
      "$(docker exec "$NAME" ollama --version | tail -1)" >> "$OUT/ollama_memory.txt"
    docker rm -f "$NAME" >/dev/null
  done
}

if [[ $steps == *" llmguard "* ]]; then
  llmguard "pi:prompts tox:prompts" --tc-n "$TC_N"
  llmguard "pi:tooloutputs tox:tooloutputs pi-chunks:tooloutputs" --per-label "$AD_N_LLMGUARD"
fi

if [[ $steps == *" ollama "* ]]; then
  ollama "--tc-n $TC_N" "--per-label $AD_N"
fi

if [[ $steps == *" cost "* ]]; then
  OUT=results/cost; mkdir -p "$OUT"
  llmguard "pi:prompts tox:prompts" --sets toxicchat --tc-n 200
  llmguard "pi:tooloutputs tox:tooloutputs pi-chunks:tooloutputs" --per-label 50
  ollama "--sets toxicchat --tc-n 200" "--per-label 50"
fi

if [[ $steps == *" mem "* ]]; then
  OUT=results/mem; mkdir -p "$OUT"; rm -f "$OUT/ollama_memory.txt"
  ollama --warmup-only --warmup-only
fi

echo done
