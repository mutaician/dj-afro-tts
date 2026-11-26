#!/usr/bin/env bash
# Add more films: download -> 5-min voice check -> (if it's really DJ Afro) full separate/embed/diarize/select.
# Usage: scripts/scale.sh ID ...      Log of pass/fail: data/scale.log
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
uv run python scripts/download.py || exit 1
for id in "$@"; do
  [ -d "data/clips/$id" ] && { echo "$id already done" | tee -a data/scale.log; continue; }
  uv run python scripts/separate.py "$id" --start 600 --dur 300 && uv run python scripts/embed.py "data/vocals/${id}_600.flac" || continue
  line=$(uv run python scripts/verify_voice.py "data/emb/${id}_600.npz" 2>/dev/null | tail -1); echo "$line" | tee -a data/scale.log
  pct=$(echo "$line" | sed -E 's/.*\(sim>0.5\) ([0-9]+)%.*/\1/')
  if [ "$pct" -lt 60 ]; then echo "REJECT $id (not DJ Afro?)" | tee -a data/scale.log; rm -f data/raw/$id.flac; continue; fi
  uv run python scripts/separate.py "$id" && uv run python scripts/embed.py "data/vocals/$id.flac" \
    && uv run python scripts/diarize.py "data/vocals/$id.flac" && uv run python scripts/select_afro.py "$id" 2>&1 | grep -v Warn | tee -a data/scale.log
  df -h /home | tail -1 | awk '{print "disk free: "$4}' | tee -a data/scale.log
done
