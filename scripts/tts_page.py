"""Listening page for a TTS run: per test sentence, the real DJ Afro clip, then each checkpoint's rendering.

  python3 scripts/tts_page.py RUN   -> data/review/tts_<RUN>.json   (serve with scripts/review.py)
"""
import json, re, sys
from pathlib import Path

run = sys.argv[1]; R = Path(f"data/tts/runs/{run}")
steps = sorted((int(p.name.split("_")[1]) for p in R.glob("samples_*")), key=int)
ev = {json.loads(l)["id"]: json.loads(l) for l in open("data/tts/eval.jsonl")}
# samples_<step>/<id>.wav (older runs) or samples_<step>/{ref,noref}/<id>.wav
vers = [(s, m) for s in steps for m in ["", "ref", "noref"] if any((R / f"samples_{s}" / m).glob("*.wav"))]
ids = sorted({p.stem for s, m in vers for p in (R / f"samples_{s}" / m).glob("*.wav")})
MODE = {"": "", "ref": " · with his clip as reference", "noref": " · no reference (learned voice only)"}
lab = lambda s, m="": ("untouched Chatterbox" if s == 0 else f"fine-tuned · step {s}") + MODE[m]
items = []
for i in ids:
    aud = [{"label": "real DJ Afro", "src": ev[i]["path"]}] + [{"label": lab(s, m), "src": str(R / f"samples_{s}" / m / f"{i}.wav")}
                                                                for s, m in vers if (R / f"samples_{s}" / m / f"{i}.wav").exists()]
    items.append({"id": i, "group": "", "label": ev[i]["text"], "audio": aud,
                  "question": "Which generated one sounds most like him (voice, speed, energy, Sheng)?",
                  "options": [lab(s, m) for s, m in vers] + ["none is close"], "notes": True})
spec = {"title": f"DJ Afro TTS · run {run}", "intro": "Each card is one sentence he really said (top player), then the same "
        "text spoken by the untouched model and by each saved checkpoint. Pick the one that sounds most like him; notes "
        "are welcome (robotic, too slow, wrong accent, glitch at the end...).", "items": items}
Path(f"data/review/tts_{run}.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1))
print(f"data/review/tts_{run}.json: {len(items)} sentences x {len(vers)} versions")
