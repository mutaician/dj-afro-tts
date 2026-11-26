"""Overlapped-speech score per frame with pyannote/segmentation-3.0 (powerset: P(>=2 speakers active)).
  uv run python scripts/overlap.py data/vocals/<tag>.flac ...  -> data/osd/<tag>.npz (t[N] frame times s, osd[N], nspk[N,4])
10 s chunks, 2.5 s hop, overlapping chunk outputs averaged per frame."""
import sys
from pathlib import Path
import librosa, numpy as np, torch
from pyannote.audio import Model

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Model.from_pretrained("pyannote/segmentation-3.0").to(dev).eval()
NSPK = np.array([0, 1, 1, 1, 2, 2, 2])   # powerset classes {}, {1}, {2}, {3}, {1,2}, {1,3}, {2,3}
SR, CH, HOP = 16000, 160000, 40000
for path in map(Path, sys.argv[1:]):
    out = Path("data/osd") / f"{path.stem}.npz"; out.parent.mkdir(parents=True, exist_ok=True)
    x, _ = librosa.load(path, sr=SR)
    starts = list(range(0, max(1, len(x) - CH) + 1, HOP))
    if starts[-1] + CH < len(x): starts.append(len(x) - CH)
    acc = cnt = None
    with torch.no_grad():
        for b in range(0, len(starts), 32):
            ss = starts[b:b + 32]
            w = torch.stack([torch.from_numpy(np.pad(x[s:s + CH], (0, max(0, CH - len(x[s:s + CH]))))) for s in ss])[:, None].to(dev)
            P = model(w).exp().cpu().numpy()                     # (B, F, 7)
            F = P.shape[1]
            if acc is None:
                fps = F / (CH / SR); n = int(len(x) / SR * fps) + F
                acc = np.zeros((n, 7)); cnt = np.zeros(n)
            for s, p in zip(ss, P):
                i = int(round(s / SR * fps)); acc[i:i + F] += p; cnt[i:i + F] += 1
    keep = cnt > 0
    Pm = acc[keep] / cnt[keep, None]
    nspk = np.stack([Pm[:, NSPK == k].sum(1) for k in range(3)], 1)
    t = np.where(keep)[0] / fps
    np.savez(out, t=t, osd=nspk[:, 2], nspk=nspk)
    print(path.stem, len(t), "frames", f"{fps:.1f} fps")
