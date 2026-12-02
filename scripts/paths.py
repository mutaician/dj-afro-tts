"""Shared location of the local ASR companion project.

All scripts that used to embed `/home/mutaician/Codes/hf-sts-test/asr-models-test`
read this instead. Set `ASR_MODELS_ROOT` to your own checkout to override the
default (the original author's path, kept so existing runs keep working).

    export ASR_MODELS_ROOT=/path/to/asr-models-test
"""
import os
from pathlib import Path

DEFAULT = Path("/home/mutaician/Codes/hf-sts-test/asr-models-test")
ASR_ROOT = Path(os.environ.get("ASR_MODELS_ROOT", str(DEFAULT)))
