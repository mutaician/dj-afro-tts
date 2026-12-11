"""Build the TTS training list from the clean clips.

  python3 scripts/tts_build.py   -> data/tts/train.jsonl, data/tts/eval.jsonl   ({id, path, text, dur, src})
train: clips that are
  - not excluded (damaged source), not in refs1 (the 41 hand-transcribed test clips -> eval instead)
  - "clean" by purity.py (no other voice, no loud movie sound in pauses), 1.5-15 s
  - not skipped by hand (can't hear / kikuyu / not afro)
  text = your hand correction if you made one, else the fine-tuned TDT (tdt-b3) transcript, kept only if it agrees
  with v2.2 (Whisper) within AGREE CER (both models heard the same thing) and has a sane speaking rate.
  Digits are spelled out (numwords.py).
eval: the refs1 clips with your reference text (real audio of the same sentence to compare against).
"""
import glob, json, re, sys, unicodedata
from pathlib import Path
sys.path.insert(0, "scripts")
from numwords import spell_numbers

AGREE, MIN_D, MAX_D = 0.30, 1.5, 15.0


def norm(t):
    t = unicodedata.normalize("NFC", t).lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"\[\?\]|<\|[^|]*\|>", " ", t); t = re.sub(r"[^\w\s'.,?!]", " ", t); t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)
    t = re.sub(r"\s+([.,?!])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


MAN = {json.loads(l)["id"]: json.loads(l) for l in open("data/clips/manifest.jsonl")}
EX = set(json.load(open("data/clips/excluded.json")))
P = json.load(open("data/clips/purity.json"))
TDT = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open("data/asr/auto/sauti-nemo-tdt-b3.jsonl")}
WSP = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open("data/asr/auto/sauti-asr-v2.2.jsonl")}
hand = {}
for p in sorted(glob.glob("data/review/correct*.answers.json")): hand.update(json.load(open(p)))
refs = json.load(open("data/review/refs1.json"))["items"]
ra = json.load(open("data/review/refs1.answers.json"))
TEST = {i["id"] for i in refs}

out, why = [], {}
for i, m in MAN.items():
    def drop(r): why[r] = why.get(r, 0) + 1
    if i in EX: drop("damaged source"); continue
    if i in TEST: continue
    if not (MIN_D <= m["dur"] <= MAX_D): drop("duration"); continue
    if P[i]["other"] > 0 or P[i]["movie"] > 0: drop("not clean (movie/other voice)"); continue
    h = hand.get(i)
    if isinstance(h, dict) and h.get("choice"):
        if h["choice"] != "correct" or not norm(h.get("text") or ""): drop("you skipped it"); continue
        text, src = norm(h["text"]), "hand"
    else:
        a, b = norm(TDT.get(i, "")), norm(WSP.get(i, ""))
        if not a: drop("no transcript"); continue
        if ed(a, b) / max(len(a), 1) > AGREE: drop("models disagree"); continue
        text, src = a, "auto"
    text = spell_numbers(text)
    rate = len(text) / m["dur"]
    if not (4 <= rate <= 28): drop("odd speaking rate"); continue
    out.append({"id": i, "path": m["path"], "text": text, "dur": m["dur"], "src": src})
ev = []
for it in refs:
    a = ra.get(it["id"])
    if isinstance(a, dict) and norm(a.get("text") or ""):
        ev.append({"id": it["id"], "path": MAN[it["id"]]["path"], "text": spell_numbers(norm(a["text"])), "dur": MAN[it["id"]]["dur"], "src": "hand"})
Path("data/tts").mkdir(parents=True, exist_ok=True)
with open("data/tts/train.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open("data/tts/eval.jsonl", "w") as f:
    for r in ev: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"train: {len(out)} clips, {sum(r['dur'] for r in out)/3600:.2f} h  (hand {sum(r['src']=='hand' for r in out)}, auto {sum(r['src']=='auto' for r in out)})")
print("dropped:", dict(sorted(why.items(), key=lambda x: -x[1])))
print(f"eval: {len(ev)} clips")
