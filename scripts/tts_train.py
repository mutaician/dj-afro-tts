"""Fine-tune Chatterbox Multilingual's T3 (text -> speech tokens, 520M Llama) on DJ Afro with LoRA.

  .venv-tts/bin/python scripts/tts_train.py NAME [--steps 4000 --bs 4 --lr 1e-4 --rank 32]
  -> data/tts/runs/NAME/lora_<step>/ (adapter), log.jsonl, samples_<step>/ (eval sentences rendered)
Conditioning prompt for each example = speech tokens from a *different* random clip of him (so the model learns
his style from the text, not by copying the prompt); speaker embedding = mean of all his clips.
The S3Gen vocoder stays frozen; at sample time it is given a fixed real reference clip of him.
Fits 8 GB: frozen base in bf16, LoRA on attention + MLP, gradient checkpointing, speech capped at 15 s.
"""
import argparse, json, random, time
from pathlib import Path
import torch, torch.nn.functional as F, soundfile as sf
from chatterbox.mtl_tts import ChatterboxMultilingualTTS, punc_norm
from chatterbox.models.t3.modules.cond_enc import T3Cond
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser(); ap.add_argument("name")
ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--every", type=int, default=1000, help="save + render samples every N steps")
ap.add_argument("--flow", default=None, help="fine-tuned S3Gen flow state dict (s3gen_train.py) to render with")
ap.add_argument("--ref", default=None, help="reference clip id for sampling (default: first eval clip)")
ap.add_argument("--no_base", action="store_true", help="skip rendering step 0")
ap.add_argument("--prompt_drop", type=float, default=0.2, help="share of batches trained with no voice prompt")
ap.add_argument("--warm", type=int, default=200)
a = ap.parse_args()
RUN = Path(f"data/tts/runs/{a.name}"); RUN.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0); random.seed(0)

tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
t3, hp = tts.t3, tts.t3.hp
if a.flow: tts.s3gen.flow.load_state_dict(torch.load(a.flow, map_location="cuda")); print("flow", a.flow, flush=True)
feats = torch.load("data/tts/feats.pt")
train = [json.loads(l) for l in open("data/tts/train.jsonl")]
evalr = [json.loads(l) for l in open("data/tts/eval.jsonl")]
train = [r for r in train if r["id"] in feats]
spk_mean = torch.stack([feats[r["id"]]["spk"] for r in train]).mean(0, keepdim=True).cuda()
prompt_pool = [feats[r["id"]]["speech_tokens"].long() for r in train if len(feats[r["id"]]["speech_tokens"]) >= 75]
print(f"train {len(train)} clips; prompt pool {len(prompt_pool)}", flush=True)

t3.to(torch.bfloat16)
t3.tfmr.gradient_checkpointing_enable()
t3.tfmr.config.use_cache = False
lcfg = LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
t3.tfmr = get_peft_model(t3.tfmr, lcfg)
for n, p in t3.named_parameters():
    if "lora_" in n: p.data = p.data.float(); p.requires_grad = True
    else: p.requires_grad = False
params = [p for p in t3.parameters() if p.requires_grad]
print(f"trainable {sum(p.numel() for p in params)/1e6:.1f}M", flush=True)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
warm = a.warm
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.1, 1 - (s - warm) / max(1, a.steps - warm))))


def batch(rows):
    B = len(rows)
    tt = [F.pad(F.pad(feats[r["id"]]["text_tokens"].long(), (1, 0), value=hp.start_text_token), (0, 1), value=hp.stop_text_token) for r in rows]
    st = [F.pad(F.pad(feats[r["id"]]["speech_tokens"].long()[:375], (1, 0), value=hp.start_speech_token), (0, 1), value=hp.stop_speech_token) for r in rows]
    tl = torch.tensor([len(x) for x in tt]); sl = torch.tensor([len(x) for x in st])
    T = torch.zeros(B, tl.max(), dtype=torch.long); S = torch.zeros(B, sl.max(), dtype=torch.long)
    for i in range(B): T[i, :tl[i]] = tt[i]; S[i, :sl[i]] = st[i]
    pr = []
    for _ in range(B):
        p = random.choice(prompt_pool); s = random.randint(0, max(0, len(p) - hp.speech_cond_prompt_len))
        p = p[s:s + hp.speech_cond_prompt_len]; pr.append(F.pad(p, (0, hp.speech_cond_prompt_len - len(p)), value=0))
    prompt = None if random.random() < a.prompt_drop else torch.stack(pr).cuda()
    cond = T3Cond(speaker_emb=spk_mean.expand(B, -1).to(torch.bfloat16), cond_prompt_speech_tokens=prompt,
                  emotion_adv=0.5 * torch.ones(B, 1, 1, device="cuda", dtype=torch.bfloat16))
    return cond, T.cuda(), tl.cuda(), S.cuda(), sl.cuda()


def t3_loss(cond, T, tl, S, sl):
    """T3.loss in chatterbox 0.1.7 hands (B, seq, V) logits to cross_entropy, which wants (B, V, seq). Same loss, fixed.
    Next-token targets: logits at position i predict token i+1."""
    out = t3(t3_cond=cond, text_tokens=T, text_token_lens=tl, speech_tokens=S, speech_token_lens=sl, training=True)
    def ce(logits, tok, lens):
        tgt = tok[:, 1:].clone(); tgt[torch.arange(tgt.size(1), device=tgt.device)[None] >= (lens[:, None] - 1)] = -100
        return F.cross_entropy(logits[:, :-1].float().transpose(1, 2), tgt, ignore_index=-100)
    return ce(out.text_logits, T, tl), ce(out.speech_logits, S, sl)


def render(step):
    """Two versions per sentence: ref/ = conditioned on one real clip of him (6 s prompt for T3, 10 s for S3Gen);
    noref/ = no audio of him at all, only the averaged voice fingerprints -> what the model itself has learned."""
    t3.eval(); t3.tfmr.config.use_cache = True
    ref = next((r for r in evalr if r["id"] == a.ref), evalr[0])
    for mode in ["ref", "noref"]:
        out = RUN / f"samples_{step}" / mode; out.mkdir(parents=True, exist_ok=True)
        tts.prepare_conditionals(ref["path"], exaggeration=0.5)
        tts.conds.t3.speaker_emb = spk_mean.float()
        if mode == "noref":
            tts.conds.t3.cond_prompt_speech_tokens = None; tts.conds.t3.cond_prompt_speech_emb = None
            g = tts.conds.gen
            g["prompt_token"] = g["prompt_token"][:, :0]; g["prompt_token_len"] = torch.zeros_like(g["prompt_token_len"])
            g["prompt_feat"] = g["prompt_feat"][:, :0]
            g["embedding"] = torch.load("data/tts/xv_mean.pt").cuda()[None].to(g["embedding"].dtype)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for r in evalr[1:13]:
                try:
                    torch.manual_seed(1)
                    w = tts.generate(r["text"], language_id="sw", exaggeration=0.5, cfg_weight=0.3, temperature=0.8)
                    sf.write(out / f"{r['id']}.wav", w.squeeze(0).float().numpy(), tts.sr)
                except Exception as e: print("render failed", mode, r["id"], repr(e), flush=True)
    # inference switches attention to eager + output_attentions for its alignment monitor: undo for training
    c = t3.tfmr.config; c.output_attentions = False; c._attn_implementation = "sdpa"
    t3.train(); t3.tfmr.config.use_cache = False


if not (RUN / "samples_0").exists() and not a.no_base: render(0)        # the untouched model, same sentences, for comparison
t3.train(); step, t0, logf = 0, time.time(), open(RUN / "log.jsonl", "a")
order = sorted(train, key=lambda r: r["dur"])
buckets = [order[i:i + a.bs] for i in range(0, len(order), a.bs)]
while step < a.steps:
    random.shuffle(buckets)
    for b in buckets:
        cond, T, tl, S, sl = batch(b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lt, ls = t3_loss(cond, T, tl, S, sl)
        loss = ls + 0.1 * lt
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 50 == 0:
            rec = {"step": step, "loss_speech": round(ls.item(), 4), "loss_text": round(lt.item(), 4), "lr": sched.get_last_lr()[0],
                   "min": round((time.time() - t0) / 60, 1), "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
        if step % a.every == 0 or step == a.steps:
            t3.tfmr.save_pretrained(RUN / f"lora_{step}"); render(step)
        if step >= a.steps: break
print("done", flush=True)
