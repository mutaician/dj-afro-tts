#!/bin/bash
# ~3 h: S3Gen flow full fine-tune (75 min), then T3 LoRA r64 15k steps rendered with the fine-tuned flow.
set -e; cd "$(dirname "$0")/.."; export TMPDIR=data/tmp PYTORCH_ALLOC_CONF=expandable_segments:True
.venv-tts/bin/python scripts/s3gen_train.py sg1 --minutes 75 --save_every_min 25 > data/tts/sg1.log 2>&1
F=$(ls -v data/tts/runs/sg1/flow_*.pt | tail -1)
.venv-tts/bin/python scripts/tts_train.py cb2 --steps 15000 --every 3000 --rank 64 --flow "$F" > data/tts/cb2.log 2>&1
