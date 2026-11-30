"""Label every 10 ms of every clip: him / other voice / movie sound / quiet, so only clips where he alone is
talking (pauses quiet) are kept for TTS.

  uv run python scripts/purity.py   (needs data/clips/inside.json from check_inside.py)  -> data/clips/purity.json
    {id: {"him": s, "other": s, "movie": s, "quiet": s, "spans": [[start, end, "other"|"movie"], ...]}}
  - speech (Silero VAD, threshold 0.3) whose 1 s speaker windows are like him (>= SIM_LOW) -> him, else other voice
  - no speech but loud (frame RMS within MOVIE_DB of his median speech level) -> movie sound (effects, music left in the vocals)
  - otherwise quiet. Runs shorter than MIN_RUN are ignored (breaths, plosives, VAD jitter).
"""
import json
from pathlib import Path
import librosa, numpy as np, torch
from silero_vad import get_speech_timestamps, load_silero_vad

SIM_LOW, MOVIE_DB, MIN_RUN, HOP = 0.25, 25.0, 0.3, 0.01
vad = load_silero_vad()
MAN = [json.loads(l) for l in open("data/clips/manifest.jsonl")]
I = json.load(open("data/clips/inside.json"))
out = {}
for k, m in enumerate(MAN):
    x, _ = librosa.load(m["path"], sr=16000); n = max(1, int(len(x) / 16000 / HOP))
    rms = librosa.feature.rms(y=x, frame_length=400, hop_length=160)[0][:n]
    db = 20 * np.log10(rms + 1e-7)
    sp = np.zeros(n, bool)
    for s in get_speech_timestamps(torch.from_numpy(x), vad, sampling_rate=16000, threshold=0.3, return_seconds=True):
        sp[int(s["start"] / HOP):int(s["end"] / HOP)] = True
    # speaker similarity per frame = mean of the 1 s windows covering it
    sim = np.full(n, np.nan); acc = np.zeros(n); cnt = np.zeros(n)
    for t, s in zip(I[m["id"]]["t"], I[m["id"]]["sim"]):
        a, b = int(t / HOP), min(n, int((t + 1.0) / HOP)); acc[a:b] += s; cnt[a:b] += 1
    sim[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0]
    ref = np.median(db[sp]) if sp.any() else db.max()
    lab = np.where(sp, np.where(np.nan_to_num(sim, nan=1.0) >= SIM_LOW, 0, 1), np.where(db > ref - MOVIE_DB, 2, 3))   # 0 him 1 other 2 movie 3 quiet
    # drop short runs of other/movie (relabel as neighbouring him/quiet)
    spans, i = [], 0
    while i < n:
        j = i
        while j < n and lab[j] == lab[i]: j += 1
        if lab[i] in (1, 2):
            if (j - i) * HOP < MIN_RUN: lab[i:j] = 0 if lab[i] == 1 else 3
            else: spans.append([round(i * HOP, 2), round(j * HOP, 2), "other" if lab[i] == 1 else "movie"])
        i = j
    c = np.bincount(lab, minlength=4) * HOP
    out[m["id"]] = {"him": round(c[0], 2), "other": round(c[1], 2), "movie": round(c[2], 2), "quiet": round(c[3], 2), "spans": spans}
    if k % 1000 == 0: print(k, "/", len(MAN), flush=True)
Path("data/clips/purity.json").write_text(json.dumps(out))
print("ok")
