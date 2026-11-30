"""Is it him for the whole clip? Fine-grained speaker check inside every clip.
  uv run python scripts/check_inside.py   -> data/clips/inside.json {id: {"t": [window starts], "sim": [...]}}
ECAPA embedding on 1.0 s windows, hop 0.25 s, only where Silero VAD hears speech; cosine to the film's reference
voice (data/clips/<film>/ref.npy, built by select_afro.py). select_afro.py only checked 2 s windows with a loose 0.4
threshold, so short actor lines (e.g. after he pauses and the movie dialogue continues) can survive inside clips."""
import json
from pathlib import Path
import librosa, numpy as np, torch
from silero_vad import get_speech_timestamps, load_silero_vad
from speechbrain.inference.speaker import EncoderClassifier

WIN, HOP = 1.0, 0.25
dev = "cuda" if torch.cuda.is_available() else "cpu"
enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="data/models/ecapa", run_opts={"device": dev})
vad = load_silero_vad()
MAN = [json.loads(l) for l in open("data/clips/manifest.jsonl")]
REF = {}
out = {}
for k, m in enumerate(MAN):
    f = m["film"]
    if f not in REF: r = np.load(f"data/clips/{f}/ref.npy"); REF[f] = r / np.linalg.norm(r)
    x, _ = librosa.load(m["path"], sr=16000)
    sp = get_speech_timestamps(torch.from_numpy(x), vad, sampling_rate=16000, threshold=0.3, return_seconds=True)
    W = []
    for s in sp:
        t = s["start"]
        while t + WIN <= s["end"] + 1e-6: W.append(t); t += HOP
        if not W or W[-1] + WIN < s["end"] - 0.3: W.append(max(s["start"], s["end"] - WIN))   # cover the tail
    if not W: out[m["id"]] = {"t": [], "sim": []}; continue
    with torch.no_grad():
        ch = [torch.from_numpy(x[int(t * 16000):int(t * 16000) + 16000]) for t in W]
        wav = torch.stack([torch.nn.functional.pad(c, (0, 16000 - len(c))) for c in ch]).to(dev)
        lens = torch.tensor([len(c) / 16000 for c in ch], device=dev)
        E = enc.encode_batch(wav, lens).squeeze(1).cpu().numpy()
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    out[m["id"]] = {"t": [round(t, 2) for t in W], "sim": [round(float(v), 3) for v in E @ REF[f]]}
    if k % 500 == 0: print(k, "/", len(MAN), flush=True)
Path("data/clips/inside.json").write_text(json.dumps(out))
print("ok")
