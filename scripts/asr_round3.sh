#!/usr/bin/env bash
# Round 3 of the Hub benchmark. Waits for the film/scale chain to finish (no parallel GPU/RAM jobs), then runs
# 13 transformers models + 2 NeMo models, each in a throwaway cache that is deleted right after.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "scale.sh|asr_trial.sh|uv cache prune" >/dev/null; do sleep 60; done
NEMO=/home/mutaician/Codes/hf-sts-test/asr-models-test/.venv-nemo/bin/python
for m in "nemotron-sw-tonykip=Tonykip/nemotron-3.5-swahili-streaming-asr" "mbaza-conformer-rw-sw=mbazaNLP/stt_rw_sw_lg_conformer_ctc_large"; do
  mkdir -p data/tmp
  TMPDIR=$PWD/data/tmp HF_HUB_CACHE=$PWD/data/hf_trial $NEMO scripts/asr_nemo.py "$m" 2>&1 | grep -E "^ok|Error" | tail -2
  rm -rf data/hf_trial data/tmp/*
done
./scripts/asr_trial.sh cdli-kenyan-nonstd-v3 voxlingua-sw-v3 leophill-sw-rw-turbo ndizi-fleurs-turbo alphaedge-swh-turbo \
  zelyanoth-sw-turbo asr-africa-small-200h mms-geopoll-sw mms-mcv-sw xlsr-1b-sw xlsr-cv16-sw w2v-bert-cv16-sw xlsr-300m-chituyi
