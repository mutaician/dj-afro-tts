"""Speaker diarization with pyannote/speaker-diarization-community-1 on vocal stems.
  uv run python scripts/diarize.py data/vocals/<tag>.flac ...  -> data/diar/<tag>.json
JSON: {"turns": [[start, end, spk]], "exclusive": [[start, end, spk]], "centroids": {spk: [..]}}  (exclusive = overlap removed)"""
import json, sys, time
from pathlib import Path
import librosa, numpy as np, torch
from pyannote.audio import Pipeline

pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
pipe.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
for path in map(Path, sys.argv[1:]):
    out = Path("data/diar") / f"{path.stem}.json"; out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists(): print("skip", path.stem); continue
    t0 = time.time()
    x, _ = librosa.load(path, sr=16000)
    res = pipe({"waveform": torch.from_numpy(x)[None], "sample_rate": 16000})
    turns = [[round(s.start, 3), round(s.end, 3), spk] for s, _, spk in res.speaker_diarization.itertracks(yield_label=True)]
    excl = [[round(s.start, 3), round(s.end, 3), spk] for s, _, spk in res.exclusive_speaker_diarization.itertracks(yield_label=True)]
    labels = res.speaker_diarization.labels()
    cents = {} if res.speaker_embeddings is None else {l: np.asarray(res.speaker_embeddings[i]).tolist() for i, l in enumerate(labels)}
    json.dump({"turns": turns, "exclusive": excl, "centroids": cents}, open(out, "w"))
    print(path.stem, len(labels), "speakers", len(turns), "turns", f"{time.time()-t0:.0f}s")
