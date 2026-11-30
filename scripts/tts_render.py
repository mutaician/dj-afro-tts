"""Render held-out sentences (real clips he said, never in training) with every checkpoint of a run.

  .venv-tts/bin/python scripts/tts_render.py RUN --first 13 --n 12 [--mode noref]
  -> data/tts/runs/RUN/samples_<step>/<mode>/<id>.wav    (then: python3 scripts/tts_page.py RUN --first 13 --n 12)
"""
import argparse, json, sys
from pathlib import Path
import soundfile as sf
sys.path.insert(0, "scripts")
from tts_infer import Voice

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--first", type=int, default=13)
ap.add_argument("--n", type=int, default=12); ap.add_argument("--mode", default="noref")
a = ap.parse_args()
ev = [json.loads(l) for l in open("data/tts/eval.jsonl")][a.first:a.first + a.n]
v = Voice(a.run)
for s in v.steps:
    out = Path(f"data/tts/runs/{a.run}/samples_{s}/{a.mode}"); out.mkdir(parents=True, exist_ok=True)
    for r in ev:
        if (out / f"{r['id']}.wav").exists(): continue
        w, _ = v.say(r["text"], step=s, mode=a.mode, seed=1)
        sf.write(out / f"{r['id']}.wav", w, v.sr)
    print("step", s, "done", flush=True)
