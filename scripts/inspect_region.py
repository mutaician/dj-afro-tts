"""Listening page for a stretch of one film: original download vs vocal stem, in short windows, with the
digital dropouts (20-500 ms of exact silence inside sound) marked.

  uv run python scripts/inspect_region.py FILM START_S END_S [--win 20]  -> data/review/inspect_<FILM>_<START>.json
  then: uv run python scripts/review.py data/review/inspect_<FILM>_<START>.json --port 8794
"""
import argparse, json
from pathlib import Path
import numpy as np, soundfile as sf

ap = argparse.ArgumentParser(); ap.add_argument("film"); ap.add_argument("start", type=float); ap.add_argument("end", type=float)
ap.add_argument("--win", type=float, default=20)
a = ap.parse_args()
OUT = Path("data/inspect"); OUT.mkdir(parents=True, exist_ok=True)


def read(p, s, e):
    with sf.SoundFile(p) as f:
        sr = f.samplerate; f.seek(int(s * sr)); x = f.read(int((e - s) * sr), dtype="float32")
    return (x.mean(1) if x.ndim > 1 else x), sr


def gaps(x, sr):
    h = int(0.005 * sr); n = len(x) // h
    q = np.abs(x[:n * h]).reshape(n, h).max(1) < 1e-4
    d = np.diff(np.r_[0, q.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    return [s * h / sr for s, e in zip(st, en) if 4 <= e - s <= 100]


man = [json.loads(l) for l in open("data/clips/manifest.jsonl") if json.loads(l)["film"] == a.film]
items, t = [], a.start
while t < a.end:
    e = min(t + a.win, a.end); tag = f"{a.film}_{t:07.1f}"
    raw, sr = read(f"data/raw/{a.film}.flac", t, e); voc, sr2 = read(f"data/vocals/{a.film}.flac", t, e)
    sf.write(OUT / f"{tag}_film.flac", raw, sr); sf.write(OUT / f"{tag}_vocals.flac", voc, sr2)
    g = gaps(raw, sr)
    clips = [m for m in man if m["end"] > t and m["start"] < e]
    mmss = lambda s: f"{int(s // 60)}:{s % 60:04.1f}"
    items.append({"id": tag, "group": f"{a.film} · {mmss(a.start)}–{mmss(a.end)}",
                  "label": f"{mmss(t)}–{mmss(e)}  ·  dropouts in the download: {len(g)}",
                  "audio": [{"label": "film (download)", "src": str(OUT / f'{tag}_film.flac')},
                            {"label": "vocals (music removed)", "src": str(OUT / f'{tag}_vocals.flac')}],
                  "question": ("Dropouts at (s into this window): " + (", ".join(f"{x - t:.1f}" for x in g) or "none") +
                               f" · our clips here: {len(clips)}. Where do you hear the glitch?"),
                  "options": ["glitch in film too", "glitch only in vocals", "no glitch"], "notes": True})
    t = e
spec = {"title": f"Glitch check · {a.film}", "intro": "Each window plays the original download and the vocal stem we cut clips from. "
        "If the film itself glitches, the source is damaged; if only the vocals do, it's our music removal.", "items": items}
p = Path(f"data/review/inspect_{a.film}_{int(a.start)}.json"); p.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
print(p, len(items), "windows")
