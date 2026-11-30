"""Fine-tune Chatterbox's S3Gen flow model (speech tokens -> mel: the stage that makes the voice *sound* like
someone) on DJ Afro. Full fine-tune of the flow encoder + CFM decoder (~110M); tokenizer, speaker encoder and
HiFiGAN vocoder stay frozen. Loss = CosyVoice conditional flow matching (flow.compute_loss), with a random 0-30 %
prefix of the target mel as the prompt, like inference where a reference clip's mel is the prefix.

  .venv-tts/bin/python scripts/s3gen_train.py NAME [--minutes 75 --bs 8 --lr 2e-5]
  -> data/tts/runs/NAME/flow_<step>.pt (state dict of s3gen.flow), log.jsonl
Cache: data/tts/feats_s3.pt (24 kHz mel + CAMPPlus x-vector per training clip).
"""
import argparse, json, random, time
from pathlib import Path
import librosa, torch, torch.nn.functional as F
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

ap = argparse.ArgumentParser(); ap.add_argument("name")
ap.add_argument("--minutes", type=float, default=75); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--save_every_min", type=float, default=25)
ap.add_argument("--max_tok", type=int, default=250, help="crop to this many speech tokens (25/s)")
a = ap.parse_args()
RUN = Path(f"data/tts/runs/{a.name}"); RUN.mkdir(parents=True, exist_ok=True)
random.seed(0); torch.manual_seed(0)
tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
s3 = tts.s3gen; flow = s3.flow
del tts.t3; torch.cuda.empty_cache()
feats = torch.load("data/tts/feats.pt")
train = [json.loads(l) for l in open("data/tts/train.jsonl")]

CACHE = Path("data/tts/feats_s3.pt")
c3 = torch.load(CACHE) if CACHE.exists() else {}
with torch.inference_mode():
    for k, r in enumerate(train):
        if r["id"] in c3: continue
        w24, _ = librosa.load(r["path"], sr=24000); w16 = librosa.resample(w24, orig_sr=24000, target_sr=16000)
        mel = s3.mel_extractor(torch.from_numpy(w24)[None].cuda()).squeeze(0)          # (80, T)
        xv = s3.speaker_encoder.inference(torch.from_numpy(w16)[None].cuda()).squeeze(0)  # (192,)
        c3[r["id"]] = {"mel": mel.half().cpu(), "xv": xv.float().cpu()}
        if k % 1000 == 0: print("cache", k, "/", len(train), flush=True)
torch.save(c3, CACHE)
torch.save(torch.stack([v["xv"] for v in c3.values()]).mean(0), "data/tts/xv_mean.pt")
train = [r for r in train if r["id"] in c3 and r["id"] in feats]
print(f"train {len(train)} clips", flush=True)

for p in s3.parameters(): p.requires_grad = False
for p in flow.parameters(): p.requires_grad = True
params = [p for p in flow.parameters()]
print(f"trainable {sum(p.numel() for p in params)/1e6:.1f}M", flush=True)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)


def batch(rows):
    toks, mels = [], []
    for r in rows:
        tk = feats[r["id"]]["speech_tokens"].long(); m = c3[r["id"]]["mel"].float()
        n = min(len(tk), m.shape[1] // 2)
        s = random.randint(0, max(0, n - a.max_tok)); e = min(n, s + a.max_tok)
        toks.append(tk[s:e]); mels.append(m[:, 2 * s:2 * e])
    tl = torch.tensor([len(t) for t in toks]); ml = tl * 2
    T = torch.zeros(len(rows), tl.max(), dtype=torch.long); M = torch.zeros(len(rows), 80, ml.max())
    for i, (t, m) in enumerate(zip(toks, mels)): T[i, :len(t)] = t; M[i, :, :m.shape[1]] = m
    xv = torch.stack([c3[r["id"]]["xv"] for r in rows])
    return {"speech_token": T, "speech_token_len": tl, "speech_feat": M, "speech_feat_len": ml, "embedding": xv}


flow.train(); t0 = time.time(); last_save = t0; step = 0; logf = open(RUN / "log.jsonl", "a"); run_loss = []
while (time.time() - t0) / 60 < a.minutes:
    random.shuffle(train)
    for i in range(0, len(train) - a.bs + 1, a.bs):
        b = batch(train[i:i + a.bs])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = flow.compute_loss(b, "cuda")["loss"]
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        step += 1; run_loss.append(loss.item())
        if step % 50 == 0:
            rec = {"step": step, "loss": round(sum(run_loss) / len(run_loss), 4), "min": round((time.time() - t0) / 60, 1),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            run_loss = []; logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
        if (time.time() - last_save) / 60 >= a.save_every_min:
            torch.save(flow.state_dict(), RUN / f"flow_{step}.pt"); last_save = time.time()
        if (time.time() - t0) / 60 >= a.minutes: break
torch.save(flow.state_dict(), RUN / f"flow_{step}.pt")
print("done", step, flush=True)
