"""Speaker embeddings on fixed windows of a vocals file: VAD speech regions cut into WIN s chunks (hop HOP s).
  uv run python scripts/embed.py data/vocals/<tag>.flac   -> data/emb/<tag>.npz  (starts, ends, emb[N,192])"""
import sys
from pathlib import Path
import librosa, numpy as np, torch
from silero_vad import get_speech_timestamps, load_silero_vad
from speechbrain.inference.speaker import EncoderClassifier

WIN, HOP, MIN = 2.0, 1.0, 1.0
dev = "cuda" if torch.cuda.is_available() else "cpu"
enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="data/models/ecapa", run_opts={"device": dev})
vad = load_silero_vad()
for path in map(Path, sys.argv[1:]):
    out = Path("data/emb") / f"{path.stem}.npz"; out.parent.mkdir(parents=True, exist_ok=True)
    x, _ = librosa.load(path, sr=16000)
    spans = get_speech_timestamps(torch.from_numpy(x), vad, sampling_rate=16000, threshold=0.3, return_seconds=True)
    W = []
    for s in spans:
        a, b = s["start"], s["end"]
        t = a
        while t < b and (min(t + WIN, b) - t) >= MIN:
            W.append((t, min(t + WIN, b))); t += HOP
    embs = []
    with torch.no_grad():
        for i in range(0, len(W), 64):
            chunk = [torch.from_numpy(x[int(a * 16000):int(b * 16000)]) for a, b in W[i:i + 64]]
            L = max(len(c) for c in chunk)
            wav = torch.stack([torch.nn.functional.pad(c, (0, L - len(c))) for c in chunk]).to(dev)
            lens = torch.tensor([len(c) / L for c in chunk], device=dev)
            embs.append(enc.encode_batch(wav, lens).squeeze(1).cpu().numpy())
    E = np.concatenate(embs); E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.savez(out, starts=np.array([w[0] for w in W]), ends=np.array([w[1] for w in W]), emb=E, src=str(path))
    print(path.stem, len(W), "windows")
