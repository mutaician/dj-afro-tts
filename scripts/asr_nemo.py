"""NeMo ASR models on the benchmark clips, reusing the Worker from asr-models-test/nemo_worker.py (offline mode).
Run with that project's NeMo venv (TMPDIR on disk: /tmp is a small RAM disk):
  TMPDIR=data/tmp <nemo venv>/bin/python scripts/asr_nemo.py [NAME=SOURCE ...]   -> data/asr/hyp/<NAME>.jsonl
SOURCE = local .nemo path or a Hugging Face repo id (its .nemo file is downloaded). No args = the two local Sauti models."""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ASR_ROOT  # noqa: E402
import soundfile as sf

T = ASR_ROOT
sys.path.insert(0, str(T))
from nemo_worker import Worker  # noqa: E402

DEFAULT = [f"{n}={T}/models/{n}/{n}.nemo" for n in ["sauti-nemo-tdt-0.6b", "sauti-nemo-stream-0.6b"]]
items = json.load(open("data/review/refs1.json"))["items"]
AUDIO = os.environ.get("ASR_AUDIO", "data/asr/wav16"); OUT = os.environ.get("ASR_OUT", "data/asr/hyp")


def resolve(src):
    if src.endswith(".nemo"): return src
    from huggingface_hub import hf_hub_download, list_repo_files
    return hf_hub_download(src, next(f for f in list_repo_files(src) if f.endswith(".nemo")))


for arg in sys.argv[1:] or DEFAULT:
    name, src = arg.split("=", 1)
    w = Worker(resolve(src), "cuda")
    if w.prompted:
        w.configure("sw-KE", [56, 13])
    w.offline(sf.read(f"{AUDIO}/{items[0]['id']}.wav", dtype="float32")[0], 30.0, "sw-KE")   # warm-up, not timed
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for i in items:
            x, _ = sf.read(f"{AUDIO}/{i['id']}.wav", dtype="float32")
            r = w.offline(x, 30.0, "sw-KE")
            f.write(json.dumps({"id": i["id"], "hyp": r["text"], "secs": r["wall_s"]}, ensure_ascii=False) + "\n")
    print("ok", name, flush=True)
    del w
    import torch; torch.cuda.empty_cache()
