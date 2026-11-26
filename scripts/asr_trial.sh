#!/usr/bin/env bash
# Benchmark Hub models one at a time in a throwaway cache (deleted after each run to save disk).
cd "$(dirname "$0")/.." || exit 1
for m in "$@"; do
  HF_HUB_CACHE=$PWD/data/hf_trial uv run python scripts/asr_hf.py "$m" 2>&1 | grep -E "^ok|Error|error:" | tail -3
  rm -rf data/hf_trial
done
uv run python scripts/asr_score.py | head -80
