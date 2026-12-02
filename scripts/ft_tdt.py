"""Fine-tune sauti-nemo-tdt-0.6b on the hand-corrected DJ Afro clips (correct*.answers.json, choice == correct).

  TMPDIR=data/tmp <nemo venv>/bin/python scripts/ft_tdt.py NAME [--epochs 30 --layers 4 --lr 5e-5 --bs 2 --accum 4]
  -> data/models/<NAME>.nemo  (best epoch by dev CER) + data/models/<NAME>.log.json
Never trains on refs1 (the 41-clip test set): make_correct.py never puts those in a batch; checked again here.
Fits 8 GB: preprocessor + lower encoder layers frozen, top --layers conformer layers + decoder + joint trained,
encoder in bf16 autocast, loss in fp32. 10% of the corrected clips are held out as dev to pick the epoch.
"""
import argparse, glob, json, random, re, site, sys, time, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ASR_ROOT  # noqa: E402
site.addsitedir("data/pylib")   # numba-cuda (numba 0.68 dropped built-in CUDA; the TDT loss kernel needs it), kept out of the shared venv

import numpy as np, soundfile as sf, torch


def _ed(a, b):  # Levenshtein distance (the NeMo venv has no jiwer; corpus rates = total edits / total ref length)
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


class jiwer:
    cer = staticmethod(lambda R, H: sum(_ed(r, h) for r, h in zip(R, H)) / sum(map(len, R)))
    wer = staticmethod(lambda R, H: sum(_ed(r.split(), h.split()) for r, h in zip(R, H)) / sum(len(r.split()) for r in R))

ap = argparse.ArgumentParser(); ap.add_argument("name")
ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--bs", type=int, default=2); ap.add_argument("--accum", type=int, default=4)
a = ap.parse_args()
import os; DEBUG = os.environ.get("FT_DEBUG") == "1"
SRC = str(ASR_ROOT / "models/sauti-nemo-tdt-0.6b/sauti-nemo-tdt-0.6b.nemo")
WAV = Path("data/asr/wav16_all")


def norm(t):  # same as asr_score.py; also the TDT's own output style (lowercase, no punctuation)
    t = unicodedata.normalize("NFC", t).lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"\[\?\]|<\|[^|]*\|>", " ", t)
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)
    return re.sub(r"\s+", " ", t).strip()


test = {i["id"] for i in json.load(open("data/review/refs1.json"))["items"]}
if Path("data/clips/excluded.json").exists(): test |= set(json.load(open("data/clips/excluded.json")))   # never train on excluded clips
data = {}
for p in sorted(glob.glob("data/review/correct*.answers.json")):
    for i, v in json.load(open(p)).items():
        if isinstance(v, dict) and v.get("choice") == "correct" and norm(v.get("text") or "") and i not in test:
            data[i] = norm(v["text"])
ids = sorted(data); random.Random(0).shuffle(ids)
nd = max(20, len(ids) // 10); dev, train = ids[:nd], ids[nd:]
print(f"train {len(train)} clips, dev {len(dev)}", flush=True)

from nemo.collections.asr.models import ASRModel  # noqa: E402
m = ASRModel.restore_from(SRC, map_location="cuda")
tok = m.tokenizer
m.joint._fused_batch_size = 1
from omegaconf import open_dict
_dc = m.cfg.decoding
with open_dict(_dc): _dc.greedy.use_cuda_graph_decoder = False   # CUDA-graph TDT decoder crashed (illegal memory access) in dev checks after training steps
m.change_decoding_strategy(_dc, verbose=False)   # joint+loss one clip at a time: the B x T x U x V tensor is what ran out of 8 GB
for p in m.parameters(): p.requires_grad = False
L = m.encoder.layers; train_mods = list(L[len(L) - a.layers:]) + [m.decoder, m.joint]
for mod in train_mods:
    for p in mod.parameters(): p.requires_grad = True
for mod in [m.encoder.pre_encode] + list(L[:len(L) - a.layers]): mod.to(torch.bfloat16)   # frozen part in bf16: saves ~1 GB
params = [p for p in m.parameters() if p.requires_grad]
print(f"trainable {sum(p.numel() for p in params)/1e6:.0f}M of {sum(p.numel() for p in m.parameters())/1e6:.0f}M params", flush=True)


def set_modes():
    m.train()
    m.preprocessor.eval()
    for mod in [m.encoder.pre_encode] + list(L[:len(L) - a.layers]): mod.eval()   # frozen: keep BatchNorm stats fixed


def batch(b):
    xs = [sf.read(WAV / f"{i}.wav", dtype="float32")[0] for i in b]
    ys = [tok.text_to_ids(data[i]) for i in b]
    X = torch.zeros(len(b), max(map(len, xs))); Y = torch.zeros(len(b), max(map(len, ys)), dtype=torch.long)
    for k, (x, y) in enumerate(zip(xs, ys)): X[k, :len(x)] = torch.from_numpy(x); Y[k, :len(y)] = torch.tensor(y)
    return (X.cuda(), torch.tensor(list(map(len, xs))).cuda(), Y.cuda(), torch.tensor(list(map(len, ys))).cuda())


def dev_cer():
    m.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        hyp = m.transcribe([str(WAV / f"{i}.wav") for i in dev], batch_size=8, verbose=False)
    hyp = [norm(getattr(h, "text", h) or "") for h in (hyp[0] if isinstance(hyp, tuple) else hyp)]
    return jiwer.cer([data[i] for i in dev], hyp), jiwer.wer([data[i] for i in dev], hyp)


opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-3, foreach=False)
steps = a.epochs * (len(train) // (a.bs * a.accum)); warm = max(1, steps // 10)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.05, (steps - s) / max(1, steps - warm))))
log = {"args": vars(a), "train": len(train), "dev": len(dev), "epochs": []}
c0, w0 = dev_cer(); log["epochs"].append({"epoch": 0, "dev_cer": c0, "dev_wer": w0})
print(f"epoch 0 (base model): dev CER {c0:.1%} WER {w0:.1%}", flush=True)
best, out = c0, Path(f"data/models/{a.name}.nemo"); out.parent.mkdir(parents=True, exist_ok=True)
for ep in range(1, a.epochs + 1):
    set_modes(); t0 = time.time(); random.Random(ep).shuffle(train)
    order = sorted(train, key=lambda i: len(data[i]))       # bucket by length to save padding/memory...
    bs = [order[k:k + a.bs] for k in range(0, len(order), a.bs)]; random.Random(ep).shuffle(bs)   # ...then shuffle buckets
    tot = 0.0
    for k, b in enumerate(bs):
        X, XL, Y, YL = batch(b)
        if DEBUG: print("batch", b, XL.tolist(), YL.tolist(), flush=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc, el = m.forward(input_signal=X, input_signal_length=XL)
        dec, tl, _ = m.decoder(targets=Y, target_length=YL)
        loss, _, _, _ = m.joint(encoder_outputs=enc.float(), decoder_outputs=dec.float(), encoder_lengths=el,
                                transcripts=Y, transcript_lengths=YL, compute_wer=False)
        (loss / a.accum).backward(); tot += loss.item()
        if (k + 1) % a.accum == 0 or k + 1 == len(bs):
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    c, w = dev_cer()
    log["epochs"].append({"epoch": ep, "loss": tot / len(bs), "dev_cer": c, "dev_wer": w, "secs": time.time() - t0})
    print(f"epoch {ep}: loss {tot/len(bs):.3f} | dev CER {c:.1%} WER {w:.1%} | {time.time()-t0:.0f}s"
          f"{'  <- best, saved' if c < best else ''}", flush=True)
    if c < best:   # save a plain fp32 model (frozen part back to fp32 for saving, then bf16 again)
        best = c; log["best_epoch"] = ep
        for mod in [m.encoder.pre_encode] + list(L[:len(L) - a.layers]): mod.float()
        m.save_to(str(out))
        for mod in [m.encoder.pre_encode] + list(L[:len(L) - a.layers]): mod.to(torch.bfloat16)
    Path(f"data/models/{a.name}.log.json").write_text(json.dumps(log, indent=1))
print("done; best dev CER", f"{best:.1%}", "->", out if out.exists() else "(base model never beaten, nothing saved)")
