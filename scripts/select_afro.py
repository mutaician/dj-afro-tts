"""Cut clean DJ Afro clips from each film using diarization + speaker-similarity (no hand labels needed).

  uv run python scripts/select_afro.py TAG ...   (needs data/vocals, data/diar, data/emb for each TAG)
  -> data/clips/<TAG>/<TAG>_<start>.flac  (44.1 kHz mono, from the vocal stem)  + data/clips/manifest.jsonl

Rule (measured on label round 1: precision 0.95, recall 0.80):
  1. DJ Afro = the speaker with the most speech in the film.
  2. Keep his exclusive (non-overlapped) turns, minus MARGIN s around any other speaker's turn.
  3. Merge pieces separated by < GAP s, split at the quietest point so clips are MIN..MAX s.
  4. Reference voice = mean ECAPA embedding of 2 s windows fully inside his clean turns.
     Drop a clip if any 2 s window inside it has similarity < SIM to that reference.
"""
import json, sys
from collections import Counter
from pathlib import Path

import librosa, numpy as np, soundfile as sf
from fix_edges import snap, fade   # move loud edges outward to a quiet frame + 10 ms fades

MARGIN, GAP, MIN, MAX, SIM = 0.2, 0.35, 1.5, 15.0, 0.4
SR = 44100
OUT = Path("data/clips")


def subtract(spans, cuts):
    """spans minus cuts (both lists of [a, b])."""
    out = []
    for a, b in spans:
        pieces = [(a, b)]
        for c, d in cuts:
            nxt = []
            for x, y in pieces:
                if d <= x or c >= y: nxt.append((x, y)); continue
                if c > x: nxt.append((x, c))
                if d < y: nxt.append((d, y))
            pieces = nxt
        out += pieces
    return out


def split_long(a, b, rms, hop):
    """Split [a, b] into pieces <= MAX at the quietest 10 ms frame within the last half of each piece."""
    res = []
    while b - a > MAX:
        lo, hi = int((a + MAX / 2) / hop), int((a + MAX) / hop)
        cut = (lo + int(np.argmin(rms[lo:hi]))) * hop
        res.append((a, cut)); a = cut
    res.append((a, b))
    return res


def main(tags):
    man = open(OUT / "manifest.jsonl", "a") if (OUT / "manifest.jsonl").exists() else None
    OUT.mkdir(parents=True, exist_ok=True)
    man = man or open(OUT / "manifest.jsonl", "w")
    for tag in tags:
        d = json.load(open(f"data/diar/{tag}.json"))
        z = np.load(f"data/emb/{tag}.npz"); ws, we, E = z["starts"], z["ends"], z["emb"]
        tot = Counter()
        for a, b, k in d["turns"]: tot[k] += b - a
        afro = tot.most_common(1)[0][0]
        mine = sorted((a, b) for a, b, k in d["exclusive"] if k == afro)
        others = [(a - MARGIN, b + MARGIN) for a, b, k in d["turns"] if k != afro]
        clean = subtract(mine, others)
        # merge small gaps
        merged = []
        for a, b in clean:
            if merged and a - merged[-1][1] < GAP: merged[-1] = (merged[-1][0], b)
            else: merged.append((a, b))
        # reference voice from windows fully inside clean regions
        inside = np.array([any(a <= x and y <= b for a, b in merged) for x, y in zip(ws, we)])
        ref = E[inside].mean(0); ref /= np.linalg.norm(ref)
        sim = E @ ref
        x, _ = librosa.load(f"data/vocals/{tag}.flac", sr=SR)
        hop = 0.01
        rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=int(SR * hop))[0]
        (OUT / tag).mkdir(exist_ok=True)
        kept = dropped_sim = dropped_short = 0.0; last = 0.0
        for a, b in merged:
            for s, e in split_long(a, b, rms, hop):
                if e - s < MIN: dropped_short += e - s; continue
                w = (ws >= s - 0.25) & (we <= e + 0.25)
                smin = float(sim[w].min()) if w.any() else None
                if smin is not None and smin < SIM: dropped_sim += e - s; continue
                cid = f"{tag}_{s:08.2f}"
                s, e, _, _ = snap(rms, s, e, last, e + 0.2); last = e
                sf.write(OUT / tag / f"{cid}.flac", fade(x[int(s * SR):int(e * SR)]), SR)
                man.write(json.dumps({"id": cid, "film": tag, "start": round(s, 3), "end": round(e, 3), "dur": round(e - s, 3),
                                      "sim_min": smin, "sim_mean": float(sim[w].mean()) if w.any() else None,
                                      "path": str(OUT / tag / f"{cid}.flac")}) + "\n")
                kept += e - s
        np.save(OUT / tag / "ref.npy", ref)
        print(f"{tag}: speakers {len(tot)}, his share {tot[afro]/sum(tot.values()):.0%} ({tot[afro]/60:.1f} min) | "
              f"kept {kept/60:.1f} min | dropped: low similarity {dropped_sim/60:.1f} min, too short {dropped_short/60:.1f} min")
    man.close()


if __name__ == "__main__":
    main(sys.argv[1:])
