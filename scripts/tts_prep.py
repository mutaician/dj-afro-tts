"""Precompute Chatterbox training features for data/tts/{train,eval}.jsonl.

  .venv-tts/bin/python scripts/tts_prep.py   -> data/tts/feats.pt  {id: {text_tokens, speech_tokens, spk}}
speech_tokens: S3 tokenizer (25 tokens/s) on the 16 kHz clip; spk: voice-encoder embedding of the clip;
text_tokens: multilingual grapheme tokenizer with language "sw" (no start/stop; added at train time).
"""
import json
from pathlib import Path
import librosa, torch
from chatterbox.mtl_tts import ChatterboxMultilingualTTS, punc_norm

S3_SR = 16000
tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
rows = [json.loads(l) for f in ["data/tts/train.jsonl", "data/tts/eval.jsonl"] for l in open(f)]
out = {}
OUT = Path("data/tts/feats.pt")
if OUT.exists(): out = torch.load(OUT)
with torch.inference_mode():
    for k, r in enumerate(rows):
        if r["id"] in out: continue
        wav, _ = librosa.load(r["path"], sr=S3_SR)
        st, sl = tts.s3gen.tokenizer.forward([wav])
        spk = torch.from_numpy(tts.ve.embeds_from_wavs([wav], sample_rate=S3_SR)).mean(0)
        tt = tts.tokenizer.text_to_tokens(punc_norm(r["text"]), language_id="sw")[0]
        out[r["id"]] = {"text_tokens": tt.cpu().short(), "speech_tokens": st[0, :sl[0]].cpu().short(), "spk": spk.cpu()}
        if k % 500 == 0: print(k, "/", len(rows), flush=True); torch.save(out, OUT)
torch.save(out, OUT)
print("ok", len(out))
