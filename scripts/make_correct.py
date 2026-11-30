"""Build a hand-correction batch from the auto transcripts.

  uv run python scripts/make_correct.py N [--hard K]   -> data/review/correct<N>.json   (serve with scripts/review.py)
Picks clips not yet corrected in any earlier batch, never the 45 benchmark clips (refs1 = test set) or clips
flagged bad. Half the batch = clips where sauti-asr-v2.2 and sauti-nemo-tdt disagree most (hard Sheng/English bits),
the rest random. Shown in film/time order so the story context helps. Text box prefill: see drafts().
"""
import argparse, glob, json, random, sys
from pathlib import Path

import re, unicodedata
import jiwer


def norm(t):  # same normalisation as asr_score.py
    t = unicodedata.normalize("NFC", t).lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"\[\?\]|<\|[^|]*\|>", " ", t)
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)
    return re.sub(r"\s+", " ", t).strip()

ap = argparse.ArgumentParser(); ap.add_argument("n", type=int); ap.add_argument("--size", type=int, default=200)
ap.add_argument("--hard", type=float, default=0.5, help="fraction taken from the most-disagreed clips")
ap.add_argument("--main", help="auto transcript (data/asr/auto/<name>.jsonl) to prefill, e.g. a local fine-tune; v2.2 (Whisper) stays as the other model")
a = ap.parse_args()

MAN = {json.loads(l)["id"]: json.loads(l) for l in open("data/clips/manifest.jsonl")}
A = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open("data/asr/auto/sauti-asr-v2.2.jsonl")}
B = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open("data/asr/auto/sauti-nemo-tdt-0.6b.jsonl")}
BAD = {"B3e5N13GkSo_02327.28", "Wq3dtwr5cwI_02243.24", "B3e5N13GkSo_01036.07", "r-F8biJW9T0_00363.72", "B3e5N13GkSo_04357.10"}
used = {i["id"] for i in json.load(open("data/review/refs1.json"))["items"]} | BAD
if Path("data/clips/excluded.json").exists(): used |= set(json.load(open("data/clips/excluded.json")))   # damaged source etc.
for p in glob.glob("data/review/correct*.json"):
    if not p.endswith(".answers.json"): used |= {i["id"] for i in json.load(open(p))["items"]}


def dis(i):
    a, b = norm(A[i]), norm(B[i])
    return jiwer.cer(a, b) if a else 1.0


EDGES = Path("data/clips/edges.json")   # cache: id -> [start loud, end loud]
edges = json.loads(EDGES.read_text()) if EDGES.exists() else {}


def cut_edge(i):  # starts/ends mid-word: audio in the outer 10-60 ms is still > 0.4 x clip RMS
    if i not in edges:
        import numpy as np, soundfile as sf
        x, sr = sf.read(MAN[i]["path"]); n = int(.06 * sr); r = np.sqrt(np.mean(x ** 2)) + 1e-9
        edges[i] = [bool(np.sqrt(np.mean(x[n // 6:n] ** 2)) / r > .4), bool(np.sqrt(np.mean(x[-n:-n // 6] ** 2)) / r > .4)]
    return any(edges[i])


# short clips cut mid-word were skipped 30% of the time (vs 9-19% for the rest) -> leave them out of batches
pool = sorted((i for i in MAN if i not in used and i in A and i in B and not (MAN[i]["dur"] < 2.5 and cut_edge(i))), key=dis, reverse=True)
k = int(a.size * a.hard)
pick = pool[:k] + random.Random(a.n).sample(pool[k:], min(a.size - k, len(pool) - k))
pick.sort(key=lambda i: (MAN[i]["film"], MAN[i]["start"]))


M = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open(f"data/asr/auto/{a.main}.jsonl")} if a.main else None


NAMES = [f"{a.main} · fine-tuned on your corrections", "v2.2 · Whisper"] if a.main else ["longer / likelier draft", "other draft"]


def drafts(i):
    if M: return M[i], A[i]
    """Which draft goes in the box (measured on batches 1+2, 318 hand-corrected clips):
    drafts mostly agree (<50% apart) -> the longer one wins (models mostly drop words);
    drafts totally different -> v2.2 (Whisper) is usually hallucinating plausible Swahili: TDT CER 0.27 vs v2.2 0.53."""
    if dis(i) >= 0.5: return B[i], A[i]
    return (A[i], B[i]) if len(norm(A[i])) >= len(norm(B[i])) else (B[i], A[i])

items = [{"id": i, "group": MAN[i]["film"], "label": f"{i}  ·  {MAN[i]['dur']:.1f}s",
          "audio": [{"label": "clip", "src": MAN[i]["path"]}],
          "question": "Fix the text so it matches exactly what he says, then press a button.",
          "options": ["correct", "skip: not afro / overlap", "skip: can't hear", "skip: kikuyu / other language"],
          "text": True, "prefill": drafts(i)[0],
          "drafts": [{"label": NAMES[0], "text": drafts(i)[0]}, {"label": NAMES[1], "text": drafts(i)[1]}]} for i in pick]
spec = {"title": f"DJ Afro transcripts · batch {a.n}",
        "intro": ("Each box starts with the more likely model guess (grey line = second model). Edit until it matches what he says — "
                  "your usual Sheng spelling, English words as English, numbers as words, "
                  "no punctuation needed — then press 'correct' "
                  "(also press it if the guess was already right). Saved on every click; stop and come back any time."),
        "items": items}
EDGES.write_text(json.dumps(edges))
out = Path(f"data/review/correct{a.n}.json"); out.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
dur = sum(MAN[i]["dur"] for i in pick)
d = [dis(i) for i in MAN if i in A and i in B]
print(f"{out}: {len(pick)} clips, {dur/60:.1f} min audio | pool left {len(pool) - len(pick)} | "
      f"model disagreement CER over all clips: median {sorted(d)[len(d)//2]:.0%}, "
      f"<5%: {sum(x < .05 for x in d)} clips, >30%: {sum(x > .3 for x in d)} clips")
