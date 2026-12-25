#!/usr/bin/env bash
# Fetch the published results that reanalyze.py reads. Nothing here needs a sign-in or a model download.
#   liu2026/   per-item detector scores from Liu (2026), MIT licence, pinned to one commit
#   arxiv/     the HTML of three arXiv papers (CC BY 4.0 / CC BY-NC-ND 4.0); only the tables we need are
#              extracted from them (extract_tables.py) and the HTML itself is not shipped
set -euo pipefail
cd "$(dirname "$0")"
LIU=5d0ae7c438a7b01be2ac0a2e8bc943e45c8f851f   # lzwhehe/benign-instruction-bench, 2026-10-25
RAW=https://raw.githubusercontent.com/lzwhehe/benign-instruction-bench/$LIU
mkdir -p liu2026/many arxiv
curl -fsSL -o liu2026/LICENSE "$RAW/LICENSE"
for f in analysis/numbers_many.json results/latency.json; do curl -fsSL -o "liu2026/$(basename "$f")" "$RAW/$f"; done
DETS="horizon-base wolf-defender promptguard2-22m promptguard2-86m promptguard1-86m qualifire-sentinel rogue-sentinel-v2
      prismor-1.5b sheltron piguard protectai-v1 protectai-v2 protectai-small-v2 jasperls testsavant-large"
for d in $DETS; do for s in adclean admatched tbeval general; do
  curl -fsSL -o "liu2026/many/${d}__${s}.json" "$RAW/results/many/${d}__${s}.json"
done; done
for id in 2606.20668v2 2605.28830v1 2610.03448v1; do
  curl -fsSL -A "guardrail-reanalysis (research)" -o "arxiv/$id.html" "https://arxiv.org/html/$id"
done
python3 -I extract_tables.py arxiv
