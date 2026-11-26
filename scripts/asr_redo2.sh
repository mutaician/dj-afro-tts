#!/usr/bin/env bash
# Re-run the round-2 models that failed on loader issues, after round 3 is done; then prune uv cache.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "asr_round3.sh|asr_trial.sh" >/dev/null; do sleep 60; done
./scripts/asr_trial.sh buzzasr-swahili geopoll-sw-turbo xlsr-400h-swahili rafatk-v2-swahili
uv cache prune 2>&1 | tail -2; df -h /home | tail -1
