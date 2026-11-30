"""Listening page for a TTS run: per test sentence, the real DJ Afro clip, then each checkpoint's rendering.

  python3 scripts/tts_page.py RUN [--modes noref] [--first 1 --n 12] [--name SUFFIX]
  -> data/review/tts_<RUN>[_SUFFIX].json   (serve with scripts/review.py)
Sentences are eval.jsonl[first:first+n] (held-out clips he really said; none are in the training set).
Samples: samples_<step>/<id>.wav (run 1) or samples_<step>/{ref,noref}/<id>.wav.
"""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--modes", default="all")
ap.add_argument("--first", type=int, default=1); ap.add_argument("--n", type=int, default=12); ap.add_argument("--name", default="")
a = ap.parse_args()
R = Path(f"data/tts/runs/{a.run}")
steps = sorted(int(p.name.split("_")[1]) for p in R.glob("samples_*"))
modes = ["", "ref", "noref"] if a.modes == "all" else a.modes.split(",")
evl = [json.loads(l) for l in open("data/tts/eval.jsonl")][a.first:a.first + a.n]
MODE = {"": "", "ref": " · with his clip as reference", "noref": " · no reference"}
lab = lambda s, m: ("untouched Chatterbox" if s == 0 else f"fine-tuned · step {s}") + MODE[m]
items, vers = [], set()
for k, e in enumerate(evl, 1):
    aud = [{"label": "real DJ Afro", "src": e["path"]}]
    for s in steps:
        for m in modes:
            f = R / f"samples_{s}" / m / f"{e['id']}.wav"
            if f.exists(): aud.append({"label": lab(s, m), "src": str(f)}); vers.add((s, m))
    items.append({"id": e["id"], "group": "", "label": f"{k}. {e['text']}", "audio": aud,
                  "question": "Which generated one sounds most like him (voice, speed, energy, pauses, Sheng)?",
                  "options": [], "notes": True})
for it in items: it["options"] = [lab(s, m) for s, m in sorted(vers)] + ["none is close"]
spec = {"title": f"DJ Afro TTS · run {a.run}" + (f" · {a.name}" if a.name else ""),
        "intro": "Each card is a sentence he really said (top player; never used in training), then the same text from "
                 "each saved checkpoint. Pick the one closest to him; notes welcome (pauses, rrr, energy, glitches...).",
        "items": items}
out = Path(f"data/review/tts_{a.run}{'_' + a.name if a.name else ''}.json")
out.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
print(f"{out}: {len(items)} sentences x {len(vers)} versions")
