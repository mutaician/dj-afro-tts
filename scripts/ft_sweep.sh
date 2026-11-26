#!/bin/bash
# Does more / different training help? Each run picks its best epoch on the 31-clip dev set, then is scored on the 41 test clips.
cd "$(dirname "$0")/.."
PY=/home/mutaician/Codes/hf-sts-test/asr-models-test/.venv-nemo/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=data/tmp
run() { name=$1; shift; echo "== $name $*"; $PY scripts/ft_tdt.py $name "$@" > data/models/$name.out 2>&1 || { echo "FAILED $name"; tail -2 data/models/$name.out; return; }
        grep -E "^done" data/models/$name.out
        [ -f data/models/$name.nemo ] && $PY scripts/asr_nemo.py sauti-nemo-$name=data/models/$name.nemo 2>&1 | grep -E "^ok"; }
run tdt-ep30   --epochs 30                 # same recipe, 2.5x longer
run tdt-lr1e4  --lr 1e-4                   # bigger steps
run tdt-l8     --layers 8 --epochs 20      # train more of the encoder (may not fit 8 GB)
run tdt-head   --layers 0 --epochs 20      # decoder + joint only (vocabulary side)
uv run python scripts/asr_score.py 2>/dev/null | grep -E "tdt"
