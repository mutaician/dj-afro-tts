"""Cloud ASR on the benchmark clips: OpenAI gpt-4o-transcribe and Gemini. Keys come from .env (OPENAI_API_KEY, GEMINI_API_KEY).

  uv run python scripts/asr_api.py openai [--prompt]      -> data/asr/hyp/gpt-4o-transcribe[-prompt].jsonl
  uv run python scripts/asr_api.py gemini [--model ID]    -> data/asr/hyp/<model id>.jsonl
Sends the 16 kHz WAV of each clip (data/asr/wav16). Resumable: clips already in the output file are skipped.
"""
import argparse, base64, json, os, time, urllib.request, uuid
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("api", choices=["openai", "gemini"])
ap.add_argument("--prompt", action="store_true", help="give the model a short context hint (separate system in the table)")
ap.add_argument("--model", default=None)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--thinking", default=None, help="Gemini thinkingLevel, e.g. low")
ap.add_argument("--sleep", type=float, default=0, help="pause between calls (free-tier rate limits)")
ap.add_argument("--key-env", default=None, help="env var holding the key (default OPENAI_API_KEY / GEMINI_API_KEY)")
a = ap.parse_args()

for line in Path(".env").read_text().splitlines() if Path(".env").exists() else []:
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"'))

HINT = ("Kenyan movie narration by DJ Afro: fast Swahili and Sheng with some English. "
        "Write the words exactly as spoken, in their usual Kenyan spelling. Do not translate.")
items = json.load(open("data/review/refs1.json"))["items"]
items = items[:a.limit] if a.limit else items


def post(url, body, headers):
    req = urllib.request.Request(url, data=body, headers=headers)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:1500]
            if e.code in (429, 500, 503) and attempt < 3:
                time.sleep(20 * (attempt + 1)); continue
            raise SystemExit(f"HTTP {e.code}: {msg}")
        except (urllib.error.URLError, TimeoutError):
            if attempt < 3: time.sleep(5); continue
            raise


def openai_one(wav):
    b = uuid.uuid4().hex
    fields = {"model": a.model or "gpt-4o-transcribe", "language": "sw", "response_format": "json"}
    if a.prompt: fields["prompt"] = HINT
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items())
    body += (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
             + wav + f"\r\n--{b}--\r\n".encode())
    r = post("https://api.openai.com/v1/audio/transcriptions", body,
             {"Authorization": f"Bearer {os.environ[a.key_env or 'OPENAI_API_KEY']}", "Content-Type": f"multipart/form-data; boundary={b}"})
    return r["text"].strip()


def gemini_one(wav):
    model = a.model or "gemini-2.5-flash"
    text = ("Transcribe this audio verbatim. " + HINT + " Output only the transcript, nothing else.")
    body = json.dumps({"contents": [{"parts": [{"text": text}, {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(wav).decode()}}]}],
                       "generationConfig": {"temperature": 0, **({"thinkingConfig": {"thinkingLevel": a.thinking}} if a.thinking else {})}}).encode()
    r = post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", body,
             {"x-goog-api-key": os.environ[a.key_env or "GEMINI_API_KEY"], "Content-Type": "application/json"})
    c = (r.get("candidates") or [{}])[0]
    if "content" not in c:      # blocked / empty answer: keep the clip, scored as an empty transcript, reason logged
        print("  no text:", c.get("finishReason"), r.get("promptFeedback", {}).get("blockReason"), flush=True)
        return ""
    return "".join(p.get("text", "") for p in c["content"].get("parts", [])).strip()


name = (a.model or "gpt-4o-transcribe") + ("-prompt" if a.prompt else "") if a.api == "openai" else (a.model or "gemini-2.5-flash")
out = Path(f"data/asr/hyp/{name}.jsonl")
done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
fn = openai_one if a.api == "openai" else gemini_one
with open(out, "a") as f:
    for i in items:
        if i["id"] in done: continue
        wav = Path(f"data/asr/wav16/{i['id']}.wav").read_bytes()
        t = time.time(); hyp = fn(wav)
        f.write(json.dumps({"id": i["id"], "hyp": hyp, "secs": round(time.time() - t, 3)}, ensure_ascii=False) + "\n"); f.flush()
        time.sleep(a.sleep)
print("ok", name)
