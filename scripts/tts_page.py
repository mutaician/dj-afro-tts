"""Listening page for a TTS run: per test sentence, the real DJ Afro clip, then each checkpoint's rendering.

  python3 scripts/tts_page.py RUN   -> data/review/tts_<RUN>.json   (serve with scripts/review.py)
"""
import json, re, sys
from pathlib import Path

run = sys.argv[1]; R = Path(f"data/tts/runs/{run}")
steps = sorted((int(p.name.split("_")[1]) for p in R.glob("samples_*")), key=int)
ev = {json.loads(l)["id"]: json.loads(l) for l in open("data/tts/eval.jsonl")}
ids = sorted({p.stem for s in steps for p in (R / f"samples_{s}").glob("*.wav")})
lab = lambda s: "untouched Chatterbox" if s == 0 else f"fine-tuned · step {s}"
items = []
for i in ids:
    aud = [{"label": "real DJ Afro", "src": ev[i]["path"]}] + [{"label": lab(s), "src": str(R / f"samples_{s}" / f"{i}.wav")}
                                                                for s in steps if (R / f"samples_{s}" / f"{i}.wav").exists()]
    items.append({"id": i, "group": "", "label": ev[i]["text"], "audio": aud,
                  "question": "Which generated one sounds most like him (voice, speed, energy, Sheng)?",
                  "options": [lab(s) for s in steps] + ["none is close"], "notes": True})
spec = {"title": f"DJ Afro TTS · run {run}", "intro": "Each card is one sentence he really said (top player), then the same "
        "text spoken by the untouched model and by each saved checkpoint. Pick the one that sounds most like him; notes "
        "are welcome (robotic, too slow, wrong accent, glitch at the end...).", "items": items}
Path(f"data/review/tts_{run}.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1))
print(f"data/review/tts_{run}.json: {len(items)} sentences x {len(steps)} versions")
