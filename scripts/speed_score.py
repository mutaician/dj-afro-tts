"""Score the speed hypothesis: CER/WER per model at each playback rate, and the paired change vs 1.0x.
  uv run python scripts/speed_score.py   -> reports/speed.html (+ printed table)
Paired bootstrap over clips: same 41 clips at each rate, so the 95% range of the CER change says whether it is real."""
import html, json, re, unicodedata
from pathlib import Path
import jiwer, numpy as np

REF = json.load(open("data/review/refs1.answers.json"))
MAN = {json.loads(l)["id"]: json.loads(l) for l in open("data/clips/manifest.jsonl")}


def norm(t):  # same as asr_score.py
    t = unicodedata.normalize("NFC", t).lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"\[\?\]|<\|[^|]*\|>", " ", t); t = re.sub(r"[^\w\s']", " ", t); t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)
    return re.sub(r"\s+", " ", t).strip()


refs = {k: norm(v["text"]) for k, v in REF.items() if v.get("text", "").strip() and not str(v.get("choice", "")).startswith("skip")}
ids = sorted(refs)
RATES = ["1.0", "0.9", "0.8", "0.7"]
rng = np.random.default_rng(0); boot = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]


def edits(r, h, unit):
    o = (jiwer.process_words if unit == "w" else jiwer.process_characters)(r, h or "<empty>")
    return o.substitutions + o.deletions + o.insertions, (len(r.split()) if unit == "w" else len(r))


models = sorted({p.stem for p in Path("data/asr/hyp_speed/1.0").glob("*.jsonl")})
res = {}
for m in models:
    E = {}
    for r in RATES:
        p = Path(f"data/asr/hyp_speed/{r}/{m}.jsonl")
        if not p.exists(): continue
        h = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open(p)}
        if not all(i in h for i in ids): continue
        E[r] = {u: np.array([edits(refs[i], norm(h[i]), u) for i in ids], float) for u in ("c", "w")}
    base = E["1.0"]
    row = {}
    for r, e in E.items():
        cer = e["c"][:, 0].sum() / e["c"][:, 1].sum(); wer = e["w"][:, 0].sum() / e["w"][:, 1].sum()
        d = [(e["c"][b, 0].sum() - base["c"][b, 0].sum()) / base["c"][b, 1].sum() for b in boot]
        row[r] = (cer, wer, *np.percentile(d, [2.5, 97.5]))
    res[m] = row

print(f"{len(ids)} clips | CER (WER) per rate; change vs 1.0x with 95% range")
for m, row in res.items():
    print(f"{m:24s} " + "  ".join(f"{r}x {c:5.1%} ({w:4.0%}) Δ[{lo:+.1%},{hi:+.1%}]" for r, (c, w, lo, hi) in row.items()))

# ---- browser page ----
esc = html.escape
def cell(r, v, base):
    c, w, lo, hi = v
    if r == "1.0": return f"<td><b>{c:.1%}</b><br><small>WER {w:.0%}</small></td>"
    d = c - base[0]; cls = "good" if hi < 0 else ("bad" if lo > 0 else "")
    return f"<td class={cls}><b>{c:.1%}</b> <span class=d>{d:+.1%}</span><br><small>WER {w:.0%} · Δ95% [{lo:+.1%}, {hi:+.1%}]</small></td>"
rows = "".join(f"<tr><td class=n>{esc(m)}</td>" + "".join(cell(r, row[r], row["1.0"]) if r in row else "<td>–</td>" for r in RATES) + "</tr>" for m, row in res.items())
ex = sorted(ids, key=lambda i: -len(refs[i]))[0]
aud = "".join(f"<div class=aud><span>{r}×</span><audio controls preload=none src='../data/asr/stretch/{r}/{ex}.wav'></audio></div>" for r in RATES)
page = f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Slow-down test</title>
<style>:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--line:#e3e2dc;--good:#2e8b57;--bad:#d64545}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#ecebe6;--mut:#9a9992;--line:#33332f;--good:#5cc08a;--bad:#ff7b7b}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:960px;margin:0 auto;padding:16px}}
table{{border-collapse:collapse;width:100%}} td,th{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
small,.d{{color:var(--mut)}} .n{{font-family:ui-monospace,monospace;font-size:13px;white-space:nowrap}} .wrap{{overflow-x:auto}}
td.good b,td.good .d{{color:var(--good)}} td.bad b,td.bad .d{{color:var(--bad)}} .aud{{display:flex;gap:10px;align-items:center;margin:4px 0}} .aud span{{min-width:40px;color:var(--mut)}}</style>
<h1>Does slowing DJ Afro down help ASR?</h1>
<p>Same {len(ids)} reference clips, slowed with ffmpeg <code>atempo</code> (pitch kept), transcribed by each model at every speed.
Δ = CER change vs the same model at 1.0×. <b style="color:var(--good)">Green</b> = reliably better (whole 95% range below 0),
<b style="color:var(--bad)">red</b> = reliably worse, plain = can't tell apart from noise.</p>
<div class=wrap><table><tr><th>model</th>{''.join(f'<th>{r}×</th>' for r in RATES)}</tr>{rows}</table></div>
<h2>Hear it</h2><p><small>{esc(ex)} — you: “{esc(refs[ex])}”</small></p>{aud}"""
Path("reports/speed.html").write_text(page); print("report: reports/speed.html")
