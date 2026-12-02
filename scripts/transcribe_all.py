"""Auto-transcribe every clip in data/clips/manifest.jsonl (first draft for hand correction / fine-tuning).

  uv run python scripts/transcribe_all.py wav        -> data/asr/wav16_all/<id>.wav   (16 kHz copies, needed by NeMo)
  uv run python scripts/transcribe_all.py hf         -> data/asr/auto/sauti-asr-v2.2.jsonl
  <nemo venv>/bin/python scripts/transcribe_all.py nemo [NAME PATH]  -> data/asr/auto/sauti-nemo-tdt-0.6b.jsonl (or NAME.jsonl)
Resumable: ids already in the output are skipped. Line: {"id", "hyp"}.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ASR_ROOT  # noqa: E402

MAN = [json.loads(l) for l in open("data/clips/manifest.jsonl")]
WAV = Path("data/asr/wav16_all"); OUT = Path("data/asr/auto")
T = ASR_ROOT


def todo(name):
    p = OUT / f"{name}.jsonl"
    done = {json.loads(l)["id"] for l in open(p)} if p.exists() else set()
    return p, [m for m in MAN if m["id"] not in done]


mode = sys.argv[1]
OUT.mkdir(parents=True, exist_ok=True)
if mode == "wav":
    import librosa, soundfile as sf
    WAV.mkdir(parents=True, exist_ok=True)
    for m in MAN:
        p = WAV / f"{m['id']}.wav"
        if not p.exists():
            sf.write(p, librosa.load(m["path"], sr=16000)[0], 16000, subtype="PCM_16")
elif mode == "hf":
    import soundfile as sf, torch
    sys.path.insert(0, "scripts")
    from asr_hf import SYSTEMS, load, decode
    name = "sauti-asr-v2.2"; fam, ck, cfg = SYSTEMS[name]
    p, rest = todo(name)
    pr, m = load(fam, ck)
    with open(p, "a") as f:
        for k, c in enumerate(rest):
            hyp = decode(fam, pr, m, sf.read(WAV / f"{c['id']}.wav", dtype="float32")[0], cfg)
            f.write(json.dumps({"id": c["id"], "hyp": hyp}, ensure_ascii=False) + "\n"); f.flush()
            if k % 200 == 0: print(name, k, "/", len(rest), flush=True)
elif mode == "nemo":
    import soundfile as sf
    sys.path.insert(0, str(T))
    from nemo_worker import Worker
    # optional: nemo NAME PATH (e.g. a local fine-tune) -> data/asr/auto/NAME.jsonl
    name, path = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("sauti-nemo-tdt-0.6b", None)
    p, rest = todo(name)
    w = Worker(path or str(T / f"models/{name}/{name}.nemo"), "cuda")
    if w.prompted: w.configure("sw-KE", [56, 13])
    with open(p, "a") as f:
        for k, c in enumerate(rest):
            r = w.offline(sf.read(WAV / f"{c['id']}.wav", dtype="float32")[0], 30.0, "sw-KE")
            f.write(json.dumps({"id": c["id"], "hyp": r["text"]}, ensure_ascii=False) + "\n"); f.flush()
            if k % 200 == 0: print(name, k, "/", len(rest), flush=True)
print("ok", mode)
