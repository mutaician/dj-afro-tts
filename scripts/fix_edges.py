"""Re-cut clip edges so no clip starts/ends in the middle of a sound (the "glitch" heard at clip ends).

  uv run python scripts/fix_edges.py            -> rewrites data/clips/<film>/*.flac + manifest.jsonl
Originals are kept in data/clips_orig/ and manifest.orig.jsonl (first run only).
Rule per edge: if the edge frame is loud, move it OUTWARD (never cuts audio the transcriber heard) to the first
quiet 10 ms frame within EXT s, never past the neighbouring clip. EXT = select_afro MARGIN, so we never reach
another speaker's diarized turn. Then a FADE s fade-in/out on every clip.
"""
import json, shutil
from collections import defaultdict
from pathlib import Path

import librosa, numpy as np, soundfile as sf

SR, HOP, EXT, FADE, QUIET = 44100, 0.01, 0.2, 0.01, 0.15   # quiet = frame rms < QUIET x clip median rms
C = Path("data/clips")


def snap(rms, s, e, lo, hi):
    """new (s, e); lo/hi = limits from neighbouring clips."""
    med = np.median(rms[int(s / HOP):int(e / HOP)]) + 1e-9
    q = lambda t: rms[min(int(t / HOP), len(rms) - 1)] < QUIET * med
    ns, ne = s, e
    if not q(s):
        for k in range(1, int(EXT / HOP) + 1):
            t = s - k * HOP
            if t < max(lo, 0): break
            if q(t): ns = t; break
    if not q(e - HOP):
        for k in range(1, int(EXT / HOP) + 1):
            t = e + k * HOP
            if t > hi: break
            if q(t): ne = t + HOP; break
    return ns, ne, q(ns), q(ne - HOP)


def fade(y):
    n = int(FADE * SR); r = np.linspace(0, 1, n)
    y = y.copy(); y[:n] *= r; y[-n:] *= r[::-1]
    return y


def main():
    if not Path("data/clips_orig").exists():
        shutil.copytree(C, "data/clips_orig"); shutil.copy(C / "manifest.jsonl", C / "manifest.orig.jsonl")
    man = [json.loads(l) for l in open(C / "manifest.orig.jsonl")]
    by = defaultdict(list)
    for m in man: by[m["film"]].append(m)
    out, st = [], defaultdict(int)
    for film, ms in by.items():
        x, _ = librosa.load(f"data/vocals/{film}.flac", sr=SR)
        rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=int(SR * HOP))[0]
        ms.sort(key=lambda m: m["start"])
        for k, m in enumerate(ms):
            lo = ms[k - 1]["end"] if k else 0.0
            hi = ms[k + 1]["start"] if k + 1 < len(ms) else len(x) / SR
            s, e, qs, qe = snap(rms, m["start"], m["end"], lo, hi)
            st["n"] += 1; st["start moved"] += s != m["start"]; st["end moved"] += e != m["end"]
            st["start still loud"] += not qs; st["end still loud"] += not qe
            sf.write(m["path"], fade(x[int(s * SR):int(e * SR)]), SR)
            out.append({**m, "start": round(s, 3), "end": round(e, 3), "dur": round(e - s, 3)})
        print(film, "done", flush=True)
    with open(C / "manifest.jsonl", "w") as f:
        for m in out: f.write(json.dumps(m) + "\n")
    print(dict(st), f"| hours {sum(m['dur'] for m in out)/3600:.2f}")


if __name__ == "__main__":
    main()
