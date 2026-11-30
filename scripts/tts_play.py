"""DJ Afro TTS playground: type any text, hear it, every take is saved automatically.

  .venv-tts/bin/python scripts/tts_play.py [--run cb2 --port 8799]      -> open http://localhost:8799
Takes: data/tts/playground/<n>.mp3 (older takes: .wav) + history.jsonl (text, checkpoint, mode, settings, seed, your stars/notes).
Same seed + same settings = same take, so a good take can be reproduced.
"""
import argparse, html, json, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import soundfile as sf
sys.path.insert(0, str(Path(__file__).parent))
from tts_infer import Voice

ap = argparse.ArgumentParser(); ap.add_argument("--run", default="cb2"); ap.add_argument("--port", type=int, default=8799)
a = ap.parse_args()
OUT = Path("data/tts/playground"); OUT.mkdir(parents=True, exist_ok=True)
HIST = OUT / "history.jsonl"
voice = Voice(a.run); LOCK = threading.Lock()


def load():
    return [json.loads(l) for l in open(HIST)] if HIST.exists() else []


def save(rows):
    tmp = HIST.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); tmp.replace(HIST)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DJ Afro Playground</title><style>
:root{--bg:#f7f6f3;--card:#fff;--ink:#1d1d1b;--mute:#6b6a66;--line:#e3e1dc;--acc:#c2410c;--star:#d97706}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#201f1d;--ink:#ecebe7;--mute:#9b9a95;--line:#34332f;--acc:#fb923c;--star:#fbbf24}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:820px;margin:0 auto;padding:24px 16px 80px}h1{font-size:22px;margin:0 0 4px}.sub{color:var(--mute);margin:0 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:12px}
textarea{width:100%;min-height:110px;font:inherit;padding:10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink);resize:vertical}
.row{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;margin-top:10px}label{color:var(--mute);font-size:13px}
select,input[type=number]{font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
input[type=number]{width:72px}button{font:inherit;padding:8px 16px;border:0;border-radius:8px;background:var(--acc);color:#fff;cursor:pointer}
button:disabled{opacity:.5}button.ghost{background:none;color:var(--mute);border:1px solid var(--line);padding:4px 10px}
audio{width:100%;margin:6px 0}.meta{color:var(--mute);font-size:12px}.txt{white-space:pre-wrap}
.star{background:none;border:0;font-size:20px;color:var(--line);padding:0 4px}.star.on{color:var(--star)}
.note{width:100%;font:inherit;font-size:13px;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
.hdr{display:flex;justify-content:space-between;gap:8px;align-items:baseline}#status{color:var(--mute);font-size:13px}
</style></head><body><main>
<h1>DJ Afro playground</h1><p class="sub">Type any text and press Generate (Ctrl+Enter). Every take is saved below, newest first.
Numbers are spoken as words; punctuation splits long text into parts.</p>
<div class="card"><textarea id="t" placeholder="mpenzi mtazamaji, karibu tena..."></textarea>
<div class="row">
<label>checkpoint <select id="step">@@STEPS@@</select></label>
<label>voice <select id="mode"><option value="noref">no reference (varied, his learned voice)</option><option value="ref">reference clip (uniform)</option></select></label>
<label>energy <input id="ex" type="number" step="0.05" min="0.25" max="2" value="0.5"></label>
<label>guidance <input id="cfg" type="number" step="0.05" min="0" max="1" value="0.3"></label>
<label>temperature <input id="temp" type="number" step="0.05" min="0.3" max="1.5" value="0.8"></label>
<label>seed <input id="seed" type="number" placeholder="random"></label>
<label title="long text is made in parts; keep the voice of the first part for the rest"><input id="cons" type="checkbox" checked> same voice across parts</label>
</div><div class="row"><button id="go">Generate</button><span id="status"></span></div></div>
<div id="hist"></div>
<script>
const $=s=>document.querySelector(s);let H=@@HIST@@;
function esc(s){return s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function card(r){return `<div class="card" data-n="${r.n}"><div class="hdr"><b>#${r.n}</b><span>
${[1,2,3].map(k=>`<button class="star ${r.stars>=k?'on':''}" data-k="${k}" title="${k} star">★</button>`).join('')}
<button class="ghost reuse">use text</button></span></div>
<div class="txt">${esc(r.text)}</div><audio controls preload="none" src="/audio/${r.n}.${r.ext||'wav'}"></audio><a class="meta" href="/audio/${r.n}.${r.ext||'wav'}" download="dj-afro-tts-${r.n}.${r.ext||'wav'}">download</a>
<div class="meta">step ${r.step} · ${r.mode=='noref'?'no reference':'reference clip'} · energy ${r.exaggeration} · guidance ${r.cfg_weight} · temp ${r.temperature} · seed ${r.seed}${r.chunks&&r.chunks.length>1?` · ${r.chunks.length} parts${r.consistent===false?' (voice not held)':' (same voice)'}`:''} · ${r.secs}s audio in ${r.gen_s}s · ${r.time}</div>
<input class="note" placeholder="note (saved automatically)" value="${esc(r.note||'')}"></div>`}
function draw(){$('#hist').innerHTML=H.slice().reverse().map(card).join('')}
async function post(u,d){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});if(!r.ok)throw new Error(await r.text());return r.json()}
async function go(){const text=$('#t').value.trim();if(!text)return;$('#go').disabled=true;$('#status').textContent='generating…';
try{const r=await post('/say',{text,step:+$('#step').value,mode:$('#mode').value,exaggeration:+$('#ex').value,cfg_weight:+$('#cfg').value,
temperature:+$('#temp').value,consistent:$('#cons').checked,seed:$('#seed').value===''?null:+$('#seed').value});H.push(r);draw();$('#status').textContent='saved as #'+r.n;
const a=document.querySelector('#hist audio');a&&a.play()}catch(e){$('#status').textContent='failed: '+e.message}$('#go').disabled=false}
$('#go').onclick=go;$('#t').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey))go()});
try{$('#t').value=localStorage.getItem('afro_draft')||''}catch(e){}
$('#t').addEventListener('input',()=>{try{localStorage.setItem('afro_draft',$('#t').value)}catch(e){}});
let tm={};$('#hist').addEventListener('input',e=>{if(!e.target.classList.contains('note'))return;const n=+e.target.closest('.card').dataset.n;
clearTimeout(tm[n]);tm[n]=setTimeout(()=>post('/meta',{n,note:e.target.value}).then(r=>{H[H.findIndex(x=>x.n==n)]=r}),400)});
$('#hist').addEventListener('click',e=>{const c=e.target.closest('.card');if(!c)return;const n=+c.dataset.n,r=H.find(x=>x.n==n);
if(e.target.classList.contains('star')){const k=+e.target.dataset.k;post('/meta',{n,stars:r.stars==k?0:k}).then(x=>{Object.assign(r,x);draw()})}
if(e.target.classList.contains('reuse')){$('#t').value=r.text;$('#step').value=r.step;$('#mode').value=r.mode;$('#ex').value=r.exaggeration;
$('#cfg').value=r.cfg_weight;$('#temp').value=r.temperature;$('#seed').value=r.seed;$('#cons').checked=r.consistent!==false;window.scrollTo(0,0)}});
draw();
</script></main></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *_): pass

    def _send(self, body, ctype="application/json", code=200):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            opts = "".join(f'<option value="{s}"{" selected" if s == voice.steps[-1] else ""}>{s}</option>' for s in voice.steps)
            self._send(PAGE.replace("@@STEPS@@", opts).replace("@@HIST@@", json.dumps(load(), ensure_ascii=False).replace("</", "<\\/")), "text/html; charset=utf-8")
        elif m := re.fullmatch(r"/audio/(\d+)\.(wav|mp3)", self.path):
            f = OUT / f"{m[1]}.{m[2]}"
            self._send(f.read_bytes(), "audio/mpeg" if m[2] == "mp3" else "audio/wav") if f.exists() else self._send("not found", "text/plain", 404)
        else: self._send("not found", "text/plain", 404)

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/say":
            text = (d.get("text") or "").strip()[:2000]
            if not text: return self._send('"empty text"', code=400)
            kw = {k: float(d[k]) for k in ["exaggeration", "cfg_weight", "temperature"]}
            with LOCK:
                t0 = time.time()
                try: wav, info = voice.say(text, step=int(d["step"]), mode=d["mode"], seed=d.get("seed"), consistent=bool(d.get("consistent", True)), **kw)
                except Exception as e: return self._send(json.dumps(repr(e)), code=500)
                rows = load(); n = max([r["n"] for r in rows], default=0) + 1
                sf.write(OUT / f"{n}.mp3", wav, voice.sr, format="MP3")
                r = {"n": n, "text": text, "step": info["step"], "mode": info["mode"], "seed": info["seed"], **kw,
                     "ext": "mp3", "chunks": info["chunks"], "consistent": info["consistent"], "secs": round(len(wav) / voice.sr, 1), "gen_s": round(time.time() - t0, 1),
                     "time": time.strftime("%Y-%m-%d %H:%M"), "stars": 0, "note": ""}
                save(rows + [r])
            self._send(json.dumps(r, ensure_ascii=False))
        elif self.path == "/meta":
            with LOCK:
                rows = load(); r = next(x for x in rows if x["n"] == int(d["n"]))
                for k in ["stars", "note"]:
                    if k in d: r[k] = d[k]
                save(rows)
            self._send(json.dumps(r, ensure_ascii=False))
        else: self._send('"not found"', code=404)


print(f"ready: http://localhost:{a.port}", flush=True)
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
