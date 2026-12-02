"""Score every data/asr/hyp/*.jsonl against your reference transcripts and write a browser report.

  uv run python scripts/asr_score.py   -> data/asr/results.json + reports/asr.html (open in the browser)
Normalisation (both sides): lowercase, apostrophes kept (ng'ombe), other punctuation removed, [?] words removed from the
reference and the matching number of hypothesis words are NOT forgiven (they count as errors), whitespace collapsed.
Clips you marked "skip" are left out. WER and CER are corpus-level (total edits / total reference words or chars).
95% intervals: bootstrap over clips. Speed = decode seconds / audio seconds (lower is faster).
"""
import html, json, re, unicodedata
from pathlib import Path

import jiwer, numpy as np

REF = json.load(open("data/review/refs1.answers.json"))
SPEC = {i["id"]: i for i in json.load(open("data/review/refs1.json"))["items"]}
MAN = {json.loads(l)["id"]: json.loads(l) for l in open("data/clips/manifest.jsonl")}


def norm(t):
    t = unicodedata.normalize("NFC", t).lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"\[\?\]|<\|[^|]*\|>", " ", t)
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)
    return re.sub(r"\s+", " ", t).strip()


refs = {k: norm(v["text"]) for k, v in REF.items() if v.get("text", "").strip() and not str(v.get("choice", "")).startswith("skip")}
ids = sorted(refs)
systems = {}
for p in sorted(Path("data/asr/hyp").glob("*.jsonl")):
    h = {json.loads(l)["id"]: json.loads(l) for l in open(p)}
    if all(i in h for i in ids):
        systems[p.stem] = h


def edits(r, h, unit):
    if unit == "w":
        o = jiwer.process_words(r, h or "<empty>"); return o.substitutions + o.deletions + o.insertions, len(r.split())
    o = jiwer.process_characters(r, h or "<empty>"); return o.substitutions + o.deletions + o.insertions, len(r)


# Where each system comes from and how to access it.
ACCESS = {
    **{f"sauti-nemo-tdt-{k}": ("yours, local", "fine-tune sweep run") for k in ["ep30", "lr1e4", "l8", "head"]},
    "sauti-nemo-tdt-b3": ("open", "mutaician/dj-afro-tts-asr, CC BY 4.0"),
    "sauti-nemo-tdt-ft1": ("yours, local", "sauti-nemo-tdt fine-tuned here on your ~290 corrected DJ Afro clips — never leaves this machine"),
    "sauti-asr-v2.2": ("private", "msingiai, internal — powers the Msingi AI API platform"),
    "sauti-asr-v2.3": ("private", "msingiai, internal"),
    "sauti-nemo-stream-0.6b": ("private", "msingiai, internal"),
    "sauti-nemo-tdt-0.6b": ("gated", "msingiai/sauti-nemo-tdt-0.6b, public after accepting terms"),
    "sauti-track-b": ("open", "msingiai/sauti-asr-track-b-preview"),
    "sauti-asr-v1": ("open", "msingiai/sauti-asr"),
    "paza-turbo": ("open", "microsoft/paza-whisper-large-v3-turbo"),
    "gpt-4o-transcribe": ("paid API", "OpenAI"), "gpt-4o-transcribe-prompt": ("paid API", "OpenAI, with context hint"),
    "gemini-3.5-transcribe": ("paid API", "Google Gemini"),
}
def access(n): return ACCESS.get(n, ("open", "public Hugging Face model"))


rng = np.random.default_rng(0)
boot = [rng.integers(0, len(ids), len(ids)) for _ in range(1000)]
res = {}
for name, h in systems.items():
    row = {}
    for unit in ("w", "c"):
        E = np.array([edits(refs[i], norm(h[i]["hyp"]), unit) for i in ids], float)
        rate = E[:, 0].sum() / E[:, 1].sum()
        bs = [E[b, 0].sum() / E[b, 1].sum() for b in boot]
        row[unit] = (rate, *np.percentile(bs, [2.5, 97.5]))
        row[unit + "_clip"] = (E[:, 0] / np.maximum(E[:, 1], 1)).tolist()
    dur = sum(MAN[i]["dur"] for i in ids)
    row["rtf"] = sum(h[i]["secs"] for i in ids) / dur
    res[name] = row
order = sorted(res, key=lambda n: res[n]["c"][0])
Path("data/asr").mkdir(exist_ok=True)
json.dump({"n_clips": len(ids), "audio_min": round(sum(MAN[i]["dur"] for i in ids) / 60, 2),
           "systems": {n: {"wer": res[n]["w"], "cer": res[n]["c"], "rtf": res[n]["rtf"], "access": access(n)} for n in order}},
          open("data/asr/results.json", "w"), indent=1)

print(f"{len(ids)} clips, {sum(MAN[i]['dur'] for i in ids)/60:.1f} min\n{'system':32s} {'WER':>18s} {'CER':>18s}  speed")
for n in order:
    w, c = res[n]["w"], res[n]["c"]
    print(f"{n:32s} {access(n)[0]:9s}{w[0]:6.1%} [{w[1]:.0%}-{w[2]:.0%}]  {c[0]:6.1%} [{c[1]:.0%}-{c[2]:.0%}]  {res[n]['rtf']:.3f}")

# ---------- browser report ----------
esc = html.escape
rows = "".join(
    f"<tr><td>{k+1}</td><td class=n>{esc(n)}</td><td><span class='tag {access(n)[0].split()[0]}' title='{esc(access(n)[1])}'>{access(n)[0]}</span>"
    f"<div class=src>{esc(access(n)[1])}</div></td><td><div class=bar style='--v:{min(res[n]['c'][0],1)*100:.0f}%'></div>"
    f"{res[n]['c'][0]:.1%} <small>[{res[n]['c'][1]:.0%}–{res[n]['c'][2]:.0%}]</small></td>"
    f"<td>{res[n]['w'][0]:.1%} <small>[{res[n]['w'][1]:.0%}–{res[n]['w'][2]:.0%}]</small></td><td>{res[n]['rtf']:.3f}</td></tr>"
    for k, n in enumerate(order))


def diff(r, h):
    """word-level alignment: wrong words in hypothesis highlighted."""
    if not h: return "<i>(empty)</i>"
    o = jiwer.process_words(r, h)
    hw, out = h.split(), []
    for c in o.alignments[0]:
        seg = " ".join(hw[c.hyp_start_idx:c.hyp_end_idx])
        if c.type == "equal": out.append(esc(seg))
        elif c.type == "delete": out.append("<del>" + "_" * 3 + "</del>")
        else: out.append(f"<mark>{esc(seg)}</mark>")
    return " ".join(out)


clips = ""
for i in ids:
    lines = "".join(f"<tr><td class=n>{esc(n)}</td><td>{res[n]['c_clip'][ids.index(i)]:.0%}</td><td>{diff(refs[i], norm(systems[n][i]['hyp']))}</td></tr>"
                    for n in order)
    clips += (f"<div class=card><div class=lab>{esc(SPEC[i]['label'])}</div><audio controls preload=none src='../{esc(MAN[i]['path'])}'></audio>"
              f"<div class=ref><b>you:</b> {esc(refs[i])}</div><table class=h>{lines}</table></div>")

page = f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>DJ Afro ASR benchmark</title>
<style>:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e3e2dc;--acc:#2f6fd6;--bad:#d64545}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#ecebe6;--mut:#9a9992;--card:#1f1f1d;--line:#33332f;--acc:#6ea0ff;--bad:#ff7b7b}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:0 auto;padding:16px}}
table{{border-collapse:collapse;width:100%}} td,th{{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
small{{color:var(--mut)}} .n{{white-space:nowrap;font-family:ui-monospace,monospace;font-size:13px}}
.bar{{height:6px;width:var(--v);background:var(--acc);border-radius:3px;margin-bottom:2px;max-width:200px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin:12px 0}} .lab{{font-weight:600}}
.ref{{margin:6px 0;padding:6px 8px;border-left:3px solid var(--acc)}} .h td{{font-size:14px}}
mark{{background:transparent;color:var(--bad);text-decoration:underline}} del{{color:var(--bad)}} audio{{width:min(380px,100%);height:36px}}
.wrap{{overflow-x:auto}} .tag{{font-size:12px;padding:1px 7px;border-radius:9px;border:1px solid var(--line);white-space:nowrap}}
.tag.private{{color:var(--bad);border-color:var(--bad)}} .tag.gated{{color:#c08a1e;border-color:#c08a1e}} .src{{font-size:12px;color:var(--mut)}}</style>
<h1>DJ Afro ASR benchmark</h1>
<p>{len(ids)} clips · {sum(MAN[i]['dur'] for i in ids)/60:.1f} min of clean DJ Afro, scored against your transcripts. Sorted by CER (character error rate —
fairer than WER for Sheng, where spelling varies). Brackets: 95% range. Speed: decode time ÷ audio time on this laptop (API = network round trip).
Access: <b>private</b> = internal msingiai model, not downloadable; <b>gated</b> = public after accepting terms; <b>open</b> = anyone can download.</p>
<div class=wrap><table><tr><th>#</th><th>system</th><th>access</th><th>CER</th><th>WER</th><th>speed</th></tr>{rows}</table></div>
<h2>Every clip</h2><p><small>Red underlined = words that differ from your transcript; ___ = word missed.</small></p>{clips}"""
Path("reports").mkdir(exist_ok=True)
Path("reports/asr.html").write_text(page)
print("report: reports/asr.html")
