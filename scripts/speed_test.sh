#!/usr/bin/env bash
# Hypothesis test: does slowing DJ Afro down (pitch kept, ffmpeg atempo) lower CER?  -> data/asr/hyp_speed/<rate>/*.jsonl
cd "$(dirname "$0")/.." || exit 1
NEMO=/home/mutaician/Codes/hf-sts-test/asr-models-test/.venv-nemo/bin/python
T=/home/mutaician/Codes/hf-sts-test/asr-models-test/models
for r in 1.0 0.9 0.8 0.7; do
  export ASR_AUDIO=data/asr/stretch/$r ASR_OUT=data/asr/hyp_speed/$r; mkdir -p $ASR_OUT data/tmp
  HF_HUB_OFFLINE=1 uv run python scripts/asr_hf.py sauti-asr-v2.2 sauti-asr-v2.3 w2v-bert-swahili 2>&1 | grep -E "^ok|Error"
  HF_HUB_CACHE=$PWD/data/hf_trial uv run python scripts/asr_hf.py mms-mcv-sw 2>&1 | grep -E "^ok|Error"
  TMPDIR=$PWD/data/tmp $NEMO scripts/asr_nemo.py "sauti-nemo-tdt-0.6b=$T/sauti-nemo-tdt-0.6b/sauti-nemo-tdt-0.6b.nemo" 2>&1 | grep -E "^ok|Error"
  rm -rf data/tmp/*; echo "done rate $r"
done
rm -rf data/hf_trial
uv run python scripts/speed_score.py
