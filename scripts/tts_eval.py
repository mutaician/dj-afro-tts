"""Objective scores for a TTS run's samples: intelligibility (our fine-tuned TDT ASR -> CER vs the text) and voice
similarity (ECAPA cosine to DJ Afro's reference voice). Real clips of the same sentences are scored too, as the ceiling.
  step 1: <nemo venv>/bin/python scripts/tts_eval.py asr RUN     -> data/tts/runs/RUN/asr.json
  step 2: uv run python scripts/tts_eval.py score RUN             -> table
"""
import json, re, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ASR_ROOT  # noqa: E402
mode, run = sys.argv[1], sys.argv[2]; R = Path(f"data/tts/runs/{run}")
ev = {json.loads(l)["id"]: json.loads(l) for l in open("data/tts/eval.jsonl")}
files = {f"{p.parent.name}/{p.stem}": str(p) for p in sorted(R.glob("samples_*/*.wav"))}
files.update({f"{p.parent.parent.name}:{p.parent.name}/{p.stem}": str(p) for p in sorted(R.glob("samples_*/*/*.wav"))})
ids = sorted({k.split("/")[1] for k in files})
files.update({f"real/{i}": ev[i]["path"] for i in ids})
if mode == "asr":
    import librosa
    sys.path.insert(0, str(ASR_ROOT))
    from nemo_worker import Worker
    w = Worker("data/models/tdt-b3.nemo", "cuda")
    out = {k: w.offline(librosa.load(p, sr=16000)[0], 30.0, "sw-KE")["text"] for k, p in files.items()}
    (R / "asr.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print("ok")
else:
    import numpy as np, librosa, torch, jiwer
    from speechbrain.inference.speaker import EncoderClassifier
    def norm(t):
        t = unicodedata.normalize("NFC", t).lower(); t = re.sub(r"[^\w\s']", " ", t); return re.sub(r"\s+", " ", t).strip()
    asr = json.loads((R / "asr.json").read_text())
    enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="data/models/ecapa", run_opts={"device": "cuda"})
    ref = np.mean([np.load(f"data/clips/{f}/ref.npy") for f in ["Wq3dtwr5cwI", "B3e5N13GkSo", "r-F8biJW9T0"]], 0); ref /= np.linalg.norm(ref)
    groups = sorted({k.split("/")[0] for k in files}, key=lambda g: (g != "real", int(g.split("_")[1].split(":")[0]) if "_" in g else -1, g))
    print(f"{'version':16} {'CER':>6} {'voice sim':>9}   (CER: lower = clearer; sim: higher = more like him; real clips = ceiling)")
    for g in groups:
        ks = [k for k in files if k.startswith(g + "/")]
        cer = jiwer.cer([norm(ev[k.split('/')[1]]["text"]) for k in ks], [norm(asr[k]) or "x" for k in ks])
        sims = []
        for k in ks:
            x = torch.from_numpy(librosa.load(files[k], sr=16000)[0])[None]
            e = enc.encode_batch(x).squeeze().cpu().numpy(); sims.append(float(e @ ref / np.linalg.norm(e)))
        print(f"{g:16} {cer:6.1%} {np.mean(sims):9.3f}")
