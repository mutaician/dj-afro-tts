"""Him vs movie scene: a classifier trained on each film's own vocals track, applied inside every clip.

  uv run python scripts/movie_clf.py   -> data/clips/moviep.json {id: {"t": [...], "p": [P(movie) per 1 s window]}}
Training windows (1 s, hop 0.5 s, where Silero VAD hears sound in the vocals track):
  him   = fully inside his diarized exclusive turns, >= 0.3 s from any edge
  movie = >= 0.5 s away from any of his turns (actors, effects, music left in the vocals)
Features: ECAPA embedding (192) + loudness. Logistic regression, pooled over films; checked leave-one-film-out.
"""
import json
from pathlib import Path
import librosa, numpy as np, torch
from silero_vad import get_speech_timestamps, load_silero_vad
from speechbrain.inference.speaker import EncoderClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SR, WIN, HOP = 16000, 1.0, 0.5
dev = "cuda" if torch.cuda.is_available() else "cpu"
enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="data/models/ecapa", run_opts={"device": dev})
vad = load_silero_vad()
MAN = [json.loads(l) for l in open("data/clips/manifest.jsonl")]
FILMS = sorted({m["film"] for m in MAN})


def feats(x, starts):
    out = []
    with torch.no_grad():
        for i in range(0, len(starts), 128):
            ch = [torch.from_numpy(x[int(t * SR):int(t * SR) + SR]) for t in starts[i:i + 128]]
            wav = torch.stack([torch.nn.functional.pad(c, (0, SR - len(c))) for c in ch]).to(dev)
            e = enc.encode_batch(wav, torch.tensor([len(c) / SR for c in ch], device=dev)).squeeze(1).cpu().numpy()
            e /= np.linalg.norm(e, axis=1, keepdims=True)
            loud = np.array([[20 * np.log10(np.sqrt(np.mean(c.numpy() ** 2)) + 1e-7)] for c in ch]) / 40
            out.append(np.hstack([e, loud]))
    return np.vstack(out) if out else np.zeros((0, 193))


X, Y, G = [], [], []
for f in FILMS:
    d = json.load(open(f"data/diar/{f}.json"))
    tot = {}
    for a, b, k in d["turns"]: tot[k] = tot.get(k, 0) + b - a
    afro = max(tot, key=tot.get)
    mine = [(a, b) for a, b, k in d["exclusive"] if k == afro]
    allmine = [(a, b) for a, b, k in d["turns"] if k == afro]
    x, _ = librosa.load(f"data/vocals/{f}.flac", sr=SR)
    sp = get_speech_timestamps(torch.from_numpy(x), vad, sampling_rate=SR, threshold=0.3, return_seconds=True)
    pos, neg = [], []
    for s in sp:
        t = s["start"]
        while t + WIN <= s["end"]:
            if any(a + 0.3 <= t and t + WIN <= b - 0.3 for a, b in mine): pos.append(t)
            elif not any(t < b + 0.5 and t + WIN > a - 0.5 for a, b in allmine): neg.append(t)
            t += HOP
    rng = np.random.default_rng(0)
    pos = sorted(rng.choice(pos, min(len(pos), 4000), replace=False)) if pos else []
    neg = sorted(rng.choice(neg, min(len(neg), 4000), replace=False)) if neg else []
    F = feats(x, list(pos) + list(neg))
    X.append(F); Y += [0] * len(pos) + [1] * len(neg); G += [f] * (len(pos) + len(neg))
    print(f"{f}: him {len(pos)} windows, movie {len(neg)} windows", flush=True)
X = np.vstack(X); Y = np.array(Y); G = np.array(G)
aucs = []
for f in FILMS:   # leave one film out
    tr, te = G != f, G == f
    if len(set(Y[te])) < 2: continue
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(X[tr], Y[tr])
    aucs.append(roc_auc_score(Y[te], clf.predict_proba(X[te])[:, 1])); print(f"  held-out {f}: AUC {aucs[-1]:.3f}")
print(f"leave-one-film-out AUC mean {np.mean(aucs):.3f}")
clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(X, Y)
# apply inside clips
out = {}
for k, m in enumerate(MAN):
    x, _ = librosa.load(m["path"], sr=SR); dur = len(x) / SR
    st = list(np.arange(0, max(dur - WIN, 0) + 1e-6, 0.25)) or [0.0]
    p = clf.predict_proba(feats(x, st))[:, 1]
    out[m["id"]] = {"t": [round(float(t), 2) for t in st], "p": [round(float(v), 3) for v in p]}
    if k % 1000 == 0: print(k, "/", len(MAN), flush=True)
Path("data/clips/moviep.json").write_text(json.dumps(out))
print("ok")
