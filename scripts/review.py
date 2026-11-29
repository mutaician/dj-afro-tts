"""Disposable browser review page. Serves a review spec and saves your answers as you go.

  uv run python scripts/review.py data/review/<name>.json [--port 8790]
Spec: {"title": str, "intro": str, "items": [{"id", "group", "label", "audio": [{"label", "src"}],
        "question", "options": [str], "notes": bool, "text": bool,
        "prefill": str (initial textarea text), "hint": str (small grey line, e.g. a second model's guess),
        "alt": str (text the "⇄ use this text" button / Alt+O swaps into the box; default = hint minus "other model: "),
        "drafts": [{"label", "text"}] (model outputs shown under the box with their names; Alt+A / Alt+B put one in the
                   box, pressing it again puts your own text back; replaces hint/alt when given)}]}
  (src paths are relative to the project root)
Views: Focus (one clip at a time, keyboard driven; default) and List (everything on one page). Sticky top bar has
progress, playback speed and the view switch. Shortcuts are listed in the bar (press ? to show/hide).
Answers: data/review/<name>.answers.json  ({item id: {"choice", "note", "text"}}), written on every change.
"""
import argparse, html, json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument("spec"); ap.add_argument("--port", type=int, default=8790)
a = ap.parse_args()
SPEC = Path(a.spec).resolve()
ANS = SPEC.with_suffix(".answers.json")

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>%(title)s</title><style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e3e2dc;--acc:#2f6fd6;--ok:#2e8b57;--warn:#b7791f}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#9a9992;--card:#1f1f1d;--line:#33332f;--acc:#6ea0ff;--ok:#5cc08a;--warn:#e0a84a}}
*{box-sizing:border-box} body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:0 auto;padding:0 16px 40px}
h1{font-size:20px;margin:14px 0 4px} h2{font-size:16px;margin:26px 0 8px;color:var(--mut)} .intro{color:var(--mut);margin:4px 0 8px}
#top{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:8px 0;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;font-size:13px;color:var(--mut)}
#top .grp{display:flex;gap:4px;align-items:center} #prog{min-width:150px} #pbar{height:3px;background:var(--line);border-radius:2px;margin-top:3px;overflow:hidden}
#pbar i{display:block;height:100%%;background:var(--ok)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0}
.card.done{border-color:var(--ok)} .lab{font-weight:600;margin-bottom:6px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
.lab small{font-weight:400;color:var(--mut)} .state{font-size:12px;font-weight:500;color:var(--ok)}
.aud{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:6px 0}.aud span{color:var(--mut);font-size:13px;min-width:70px}
audio{width:min(420px,100%%);height:36px}
.q{margin-top:8px;color:var(--mut);font-size:14px} .opts{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.hint{color:var(--mut);font-size:13px;margin-top:6px;font-family:ui-monospace,monospace}
.hint .swap{font-family:system-ui,sans-serif;font-size:12px;padding:1px 9px;margin-left:6px}
.drafts{margin-top:8px;display:grid;gap:6px}
.draft{display:grid;grid-template-columns:auto 1fr auto;gap:4px 10px;align-items:baseline;padding:6px 8px;border:1px solid var(--line);border-radius:8px}
.draft.same{border-color:var(--acc)} .draft b{font-size:12px;font-weight:600;color:var(--mut);white-space:nowrap}
.draft span{font-family:ui-monospace,monospace;font-size:13px;overflow-wrap:anywhere}
.draft button{font-size:12px;padding:1px 9px;white-space:nowrap}
@media (max-width:560px){.draft{grid-template-columns:1fr auto}.draft span{grid-column:1/-1;grid-row:2}}
button{font:inherit;font-size:13px;padding:4px 11px;border-radius:16px;border:1px solid var(--line);background:transparent;color:var(--fg);cursor:pointer}
button.on{background:var(--acc);border-color:var(--acc);color:#fff} button:disabled{opacity:.4;cursor:default}
textarea,input{font:inherit;width:100%%;margin-top:8px;padding:8px 10px;border-radius:8px;border:1px solid var(--line);background:transparent;color:var(--fg)}
textarea:focus,input:focus{outline:2px solid var(--acc);outline-offset:0;border-color:transparent}
kbd{font:11px ui-monospace,monospace;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px;color:var(--fg)}
#keys{display:none;width:100%%;padding:6px 0 2px;line-height:1.9} #keys.show{display:block}
/* focus view: only the current card */
body.focus .card{display:none} body.focus .card.cur{display:block;margin-top:16px} body.focus h2{display:none}
body.focus .card.cur textarea{font-size:17px;min-height:110px}
#nav{display:none;gap:8px;margin-top:10px;align-items:center} body.focus #nav{display:flex}
body.list #nav{display:none} #saved{margin-left:auto;font-size:12px;color:var(--mut)}
</style>
<h1>%(title)s</h1><div class=intro>%(intro)s</div>
<div id=top>
 <div id=prog><span id=progt></span><div id=pbar><i></i></div></div>
 <div class=grp id=speed>speed</div>
 <div class=grp>view <button id=vFocus>Focus</button><button id=vList>List</button></div>
 <button id=keysBtn title="keyboard shortcuts (?)">⌨ shortcuts</button>
 <div id=keys>
  <kbd>Ctrl</kbd>+<kbd>Enter</kbd> first option (e.g. correct) → next &nbsp;·&nbsp;
  <kbd>Esc</kbd> play / pause &nbsp;·&nbsp; <kbd>Alt</kbd>+<kbd>R</kbd> replay from start &nbsp;·&nbsp;
  <kbd>Alt</kbd>+<kbd>,</kbd> / <kbd>Alt</kbd>+<kbd>.</kbd> back / forward 2 s &nbsp;·&nbsp;
  <kbd>Alt</kbd>+<kbd>↑</kbd> / <kbd>Alt</kbd>+<kbd>↓</kbd> previous / next clip &nbsp;·&nbsp;
  <kbd>Alt</kbd>+<kbd>1</kbd>…<kbd>4</kbd> speed &nbsp;·&nbsp;
  <kbd>Alt</kbd>+<kbd>S</kbd> / <kbd>Alt</kbd>+<kbd>H</kbd> / <kbd>Alt</kbd>+<kbd>K</kbd> 2nd / 3rd / 4th option (skips) → next &nbsp;·&nbsp;
  <kbd>Alt</kbd>+<kbd>N</kbd> next unanswered &nbsp;·&nbsp;
  <kbd>Alt</kbd>+<kbd>A</kbd> / <kbd>Alt</kbd>+<kbd>B</kbd> put model A / B text in the box (again = back to your text)
 </div>
</div>
<div id=list></div>
<div id=nav><button id=prev>← prev</button><button id=next>next →</button><button id=nextU>next unanswered ⇥</button><span id=saved></span></div>
<script>
const items=%(items)s; let ans=%(ans)s;
const $=s=>document.querySelector(s), list=$('#list');
const store={get(k,d){try{return localStorage.getItem(k)??d}catch(e){return d}},set(k,v){try{localStorage.setItem(k,v)}catch(e){}}};
const KEY='review:'+%(specname)s;
const done=i=>!!(ans[i.id]&&(ans[i.id].choice||ans[i.id].text));
let timer={};
function save(id,quiet){fetch('/answer',{method:'POST',body:JSON.stringify({id,...ans[id]})}).then(()=>{$('#saved').textContent='saved ✓'});if(!quiet)draw()}
function draw(){const n=items.filter(done).length;$('#progt').textContent=`${n} / ${items.length} done`+(view==='focus'?` · clip ${cur+1}`:'');
 $('#pbar i').style.width=(100*n/items.length)+'%%';
 items.forEach(i=>{const c=document.getElementById('c_'+i.id);c.classList.toggle('done',done(i));
  c.querySelector('.state').textContent=ans[i.id]&&ans[i.id].choice?'✓ '+ans[i.id].choice:'';
  c.querySelectorAll('.opts button').forEach(b=>b.classList.toggle('on',!!(ans[i.id]&&ans[i.id].choice===b.dataset.v)))})}
let g=null;
items.forEach((i,k)=>{ if(i.group!==g){g=i.group;const h=document.createElement('h2');h.textContent=g;list.append(h)}
 const c=document.createElement('div');c.className='card';c.id='c_'+i.id;c.dataset.k=k;
 c.innerHTML=`<div class=lab><span class=t></span><span class=state></span></div>`+i.audio.map(x=>`<div class=aud><span></span><audio controls preload=none src="/f/${encodeURI(x.src)}"></audio></div>`).join('')
  +(i.text?`<textarea rows=3 spellcheck=false autocorrect=off autocapitalize=off placeholder="type exactly what he says (lowercase ok, no punctuation needed)"></textarea>`:'')
  +(i.drafts?`<div class=drafts>${i.drafts.map((d,j)=>`<div class=draft><b></b><span></span><button title="Alt+${'AB'[j]||''}">use ${'AB'[j]||''}</button></div>`).join('')}</div>`:'')
  +(i.hint&&!i.drafts?`<div class=hint><span></span>${alt(i)!=null&&i.text?' <button class=swap title="Alt+O">⇄ use this text</button>':''}</div>`:'')+`<div class=q></div><div class=opts></div>`+(i.notes?`<input placeholder="note (optional)">`:'');
 c.querySelector('.lab .t').innerHTML=''; c.querySelector('.lab .t').append(i.label, Object.assign(document.createElement('small'),{textContent:'  · '+(i.group||'')}));
 c.querySelector('.q').textContent=i.question; if(i.hint)c.querySelector('.hint span').textContent=i.hint;
 const sw=c.querySelector('.swap'); if(sw)sw.onclick=()=>swap(i);
 if(i.drafts)c.querySelectorAll('.draft').forEach((r,j)=>{r.querySelector('b').textContent=(('AB'[j]||'')+' · '+i.drafts[j].label);
  r.querySelector('span').textContent=i.drafts[j].text;r.querySelector('button').onclick=()=>useDraft(i,j)});
 c.querySelectorAll('.aud span').forEach((s,j)=>s.textContent=i.audio[j].label);
 const o=c.querySelector('.opts'); i.options.forEach((v,j)=>{const b=document.createElement('button');b.textContent=v;b.dataset.v=v;
  b.title=['Ctrl+Enter','Alt+S','Alt+H','Alt+K'][j]||'';
  b.onclick=()=>choose(i,v,view==='focus');o.append(b)});
 const inp=c.querySelector('input'); if(inp){inp.value=(ans[i.id]||{}).note||'';inp.oninput=()=>{ans[i.id]={...(ans[i.id]||{}),note:inp.value};clearTimeout(timer[i.id]);timer[i.id]=setTimeout(()=>save(i.id,true),500)}}
 const ta=c.querySelector('textarea'); if(ta){ta.value=(ans[i.id]||{}).text??i.prefill??'';
  ta.oninput=()=>{ans[i.id]={...(ans[i.id]||{}),text:ta.value};marks(i);$('#saved').textContent='…';clearTimeout(timer[i.id]);timer[i.id]=setTimeout(()=>save(i.id,true),500)}}
 c.addEventListener('focusin',()=>{if(view==='list'){cur=k}});
 list.append(c)});
function alt(i){return i.alt??(i.hint&&i.hint.startsWith('other model: ')?i.hint.slice(13):null)}
const keep={};   // what was in the box before swapping, so a second swap puts it back
function swap(i){const c=document.getElementById('c_'+i.id),t=c.querySelector('textarea'),a=alt(i);if(!t||a==null)return;
 if(keep[i.id]!=null&&t.value===a){t.value=keep[i.id];keep[i.id]=null}else{keep[i.id]=t.value;t.value=a}
 c.querySelector('.swap').textContent=keep[i.id]!=null?'⇄ back to my text':'⇄ use this text';
 ans[i.id]={...(ans[i.id]||{}),text:t.value};save(i.id,true);t.focus();t.selectionStart=t.selectionEnd=t.value.length}
function marks(i){const c=document.getElementById('c_'+i.id),t=c.querySelector('textarea');if(!i.drafts||!t)return;
 c.querySelectorAll('.draft').forEach((r,j)=>{const on=t.value===i.drafts[j].text;r.classList.toggle('same',on);
  r.querySelector('button').textContent=on&&keep[i.id]!=null?'⇄ back to my text':'use '+('AB'[j]||'')})}
function useDraft(i,j){const c=document.getElementById('c_'+i.id),t=c.querySelector('textarea'),d=i.drafts&&i.drafts[j];if(!t||!d)return;
 if(t.value===d.text&&keep[i.id]!=null){t.value=keep[i.id];keep[i.id]=null}
 else{if(!i.drafts.some(x=>x.text===t.value))keep[i.id]=t.value;else if(keep[i.id]==null)keep[i.id]=t.value;t.value=d.text}
 ans[i.id]={...(ans[i.id]||{}),text:t.value};save(i.id,true);marks(i);t.focus();t.selectionStart=t.selectionEnd=t.value.length}
function choose(i,v,advance){const t=document.getElementById('c_'+i.id).querySelector('textarea');
 ans[i.id]={...(ans[i.id]||{}),choice:v,...(t?{text:t.value}:{})};clearTimeout(timer[i.id]);save(i.id);if(advance)go(cur+1,true)}
// ---- current clip / focus view ----
let cur=0, view=store.get(KEY+':view','focus');
const card=()=>document.getElementById('c_'+items[cur].id), audio=()=>card().querySelector('audio');
function go(k,play){if(k<0||k>=items.length)return;document.querySelectorAll('audio').forEach(a=>a.pause());
 card().classList.remove('cur');cur=k;const c=card();c.classList.add('cur');store.set(KEY+':cur',cur);
 if(view==='list')c.scrollIntoView({block:'center',behavior:'smooth'});
 const t=c.querySelector('textarea');if(t){t.focus({preventScroll:view==='list'});t.selectionStart=t.selectionEnd=t.value.length}
 if(play){const a=audio();a.currentTime=0;a.play().catch(()=>{})}
 $('#prev').disabled=cur===0;$('#next').disabled=cur===items.length-1;draw()}
function nextUnanswered(){for(let j=1;j<=items.length;j++){const k=(cur+j)%%items.length;if(!done(items[k]))return go(k,true)}}
function setView(v){view=v;store.set(KEY+':view',v);document.body.className=v;$('#vFocus').classList.toggle('on',v==='focus');$('#vList').classList.toggle('on',v==='list');go(cur,false)}
$('#vFocus').onclick=()=>setView('focus');$('#vList').onclick=()=>setView('list');
$('#prev').onclick=()=>go(cur-1,true);$('#next').onclick=()=>go(cur+1,true);$('#nextU').onclick=nextUnanswered;
$('#keysBtn').onclick=()=>$('#keys').classList.toggle('show');
// ---- speed (sticky) ----
const RATES=[0.6,0.75,0.9,1];let rate=+store.get(KEY+':rate',1);
RATES.forEach((r,j)=>{const b=document.createElement('button');b.textContent=r+'×';b.title='Alt+'+(j+1);b.dataset.r=r;b.onclick=()=>setRate(r);$('#speed').append(b)});
function setRate(r){rate=r;store.set(KEY+':rate',r);document.querySelectorAll('#speed button').forEach(b=>b.classList.toggle('on',+b.dataset.r===r));document.querySelectorAll('audio').forEach(a=>{a.playbackRate=r;a.preservesPitch=true})}
document.addEventListener('play',e=>{e.target.playbackRate=rate;e.target.preservesPitch=true;document.querySelectorAll('audio').forEach(x=>{if(x!==e.target)x.pause()})},true);
// ---- keyboard ----
document.addEventListener('keydown',e=>{const i=items[cur],a=audio(),k=e.key.toLowerCase();let hit=true;
 if(e.ctrlKey&&e.key==='Enter'){if(i.options.length)choose(i,i.options[0],true);else go(cur+1,true)}
 else if(e.key==='Escape'){a.paused?a.play().catch(()=>{}):a.pause()}
 else if(e.altKey&&k==='r'){a.currentTime=0;a.play().catch(()=>{})}
 else if(e.altKey&&(k===','||e.code==='Comma')){a.currentTime=Math.max(0,a.currentTime-2)}
 else if(e.altKey&&(k==='.'||e.code==='Period')){a.currentTime=Math.min(a.duration||1e9,a.currentTime+2)}
 else if(e.altKey&&e.key==='ArrowUp'){go(cur-1,true)}
 else if(e.altKey&&e.key==='ArrowDown'){go(cur+1,true)}
 else if(e.altKey&&k==='n'){nextUnanswered()}
 else if(e.altKey&&k==='o'){i.drafts?useDraft(i,1):swap(i)}
 else if(e.altKey&&(k==='a'||e.code==='KeyA')&&i.drafts){useDraft(i,0)}
 else if(e.altKey&&(k==='b'||e.code==='KeyB')&&i.drafts){useDraft(i,1)}
 else if(e.altKey&&(k==='k'||e.code==='KeyK')&&i.options[3]){choose(i,i.options[3],true)}
 else if(e.altKey&&/^Digit[1-4]$/.test(e.code)){setRate(RATES[+e.code.slice(5)-1])}
 else if(e.altKey&&k==='s'&&i.options[1]){choose(i,i.options[1],true)}
 else if(e.altKey&&k==='h'&&i.options[2]){choose(i,i.options[2],true)}
 else if(e.key==='?'&&!/TEXTAREA|INPUT/.test(document.activeElement.tagName)){$('#keys').classList.toggle('show')}
 else hit=false;
 if(hit){e.preventDefault();e.stopPropagation()}},true);
// start: last position, or first unanswered
setRate(rate);
cur=Math.min(+store.get(KEY+':cur',-1),items.length-1);
if(cur<0||done(items[cur])){cur=0;const f=items.findIndex(i=>!done(i));if(f>=0)cur=f}
setView(view);items.forEach(marks);
</script>"""


class H(SimpleHTTPRequestHandler):
    def log_message(self, *_): pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            spec = json.loads(SPEC.read_text())
            ans = json.loads(ANS.read_text()) if ANS.exists() else {}
            body = PAGE % {"title": html.escape(spec["title"]), "intro": html.escape(spec.get("intro", "")),
                           "items": json.dumps(spec["items"]), "ans": json.dumps(ans), "specname": json.dumps(SPEC.stem)}
            return self._send(body.encode(), "text/html; charset=utf-8")
        if self.path.startswith("/f/"):
            from urllib.parse import unquote
            p = (ROOT / unquote(self.path[3:])).resolve()
            if ROOT in p.parents and p.is_file():
                self.path = "/" + str(p.relative_to(ROOT))
                return super().do_GET()
        self.send_error(404)

    def do_POST(self):
        if self.path != "/answer":
            return self.send_error(404)
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ans = json.loads(ANS.read_text()) if ANS.exists() else {}
        ans[d.pop("id")] = d
        ANS.write_text(json.dumps(ans, indent=1, ensure_ascii=False))
        self._send(b"ok", "text/plain")

    def _send(self, body, ctype):
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", len(body))
        self.end_headers(); self.wfile.write(body)


if __name__ == "__main__":
    import functools
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(H, directory=str(ROOT)))
    print(f"review page: http://localhost:{a.port}  (answers -> {ANS.relative_to(ROOT)})")
    srv.serve_forever()
