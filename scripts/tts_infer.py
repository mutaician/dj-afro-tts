"""Load the fine-tuned DJ Afro Chatterbox (S3Gen flow + every T3 LoRA checkpoint of a run) and synthesize any text.

  from tts_infer import Voice
  v = Voice("cb2"); wav, info = v.say("habari yako", step=3000)  # numpy float32 at v.sr
Text gets the same treatment as the training text: lower case, punctuation , . ? ! kept (long text is split into
sentence chunks), digits as words. Long text is split at . ! ? and joins of ~180 characters; the pieces are joined
with a short pause.
mode "noref": no audio of him, only averaged voice fingerprints (the voice the model learned; varies per take).
mode "ref":   conditioned on a reference recording passed as reference_path, or the first local evaluation clip.
"""
import json, random, re, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
sys.path.insert(0, str(Path(__file__).parent))
from numwords import spell_numbers
from chatterbox.mtl_tts import ChatterboxMultilingualTTS, Conditionals, T3Cond
from peft import PeftModel


def norm(t):
    t = t.lower().replace("’", "'"); t = re.sub(r"[^\w\s'.,?!]", " ", t)
    t = re.sub(r"\s+([.,?!])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def chunks(text, n=180):
    out, cur = [], ""
    for s in re.split(r"(?<=[.!?\n])\s+", text.strip()):
        for piece in re.split(r"(?<=[,;:])\s+", s) if len(s) > n else [s]:
            if cur and len(cur) + len(piece) > n: out.append(cur); cur = piece
            else: cur = (cur + " " + piece).strip()
        if cur and re.search(r"[.!?]$", cur): out.append(cur); cur = ""
    if cur: out.append(cur)
    return [c for c in (spell_numbers(norm(c)) for c in out) if c]


class Voice:
    def __init__(self, run="cb2", flow=None):
        R = Path(f"data/tts/runs/{run}")
        flow = flow or sorted(Path("data/tts/runs/sg1").glob("flow_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[-1]
        self.tts = tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
        self.base_gen = tts.conds.gen
        tts.s3gen.flow.load_state_dict(torch.load(flow, map_location="cuda"))
        self.steps = sorted(int(p.name.split("_")[1]) for p in R.glob("lora_*"))
        t3 = tts.t3; t3.to(torch.bfloat16)
        t3.tfmr = PeftModel.from_pretrained(t3.tfmr, str(R / f"lora_{self.steps[0]}"), adapter_name=str(self.steps[0]))
        for s in self.steps[1:]: t3.tfmr.load_adapter(str(R / f"lora_{s}"), adapter_name=str(s))
        t3.eval(); self.sr = tts.sr
        sp = Path("data/tts/spk_mean.pt")
        if not sp.exists():
            feats = torch.load("data/tts/feats.pt"); ids = [json.loads(l)["id"] for l in open("data/tts/train.jsonl")]
            torch.save(torch.stack([feats[i]["spk"] for i in ids if i in feats]).mean(0, keepdim=True), sp)
        self.spk = torch.load(sp).cuda(); self.xv = torch.load("data/tts/xv_mean.pt").cuda()

    def _conds(self, mode, exaggeration, reference_path):
        tts = self.tts
        if mode == "noref":
            g = self.base_gen
            tts.conds = Conditionals(
                T3Cond(speaker_emb=self.spk.float(), emotion_adv=self.spk.new_full((1, 1, 1), exaggeration)),
                {
                    "prompt_token": g["prompt_token"][:, :0],
                    "prompt_token_len": torch.zeros_like(g["prompt_token_len"]),
                    "prompt_feat": g["prompt_feat"][:, :0],
                    "prompt_feat_len": None,
                    "embedding": self.xv[None].to(g["embedding"].dtype),
                },
            )
        else:
            if reference_path is None:
                with open("data/tts/eval.jsonl") as f:
                    reference_path = json.loads(f.readline())["path"]
            tts.prepare_conditionals(reference_path, exaggeration=exaggeration)
            tts.conds.t3.speaker_emb = self.spk.float()

    @torch.inference_mode()
    def say(self, text, step=None, mode="noref", exaggeration=0.5, cfg_weight=0.3, temperature=0.8, seed=None, pause=0.25,
            consistent=True, *, reference_path=None):
        """consistent: long text is generated in parts; with True, the first part(s) generated (>= 2 s) become the reference for the
        remaining parts, so the voice stays the same through one take (each take still differs from the next)."""
        step = step or self.steps[-1]
        seed = random.randint(0, 10**6) if seed is None else int(seed)
        tf = self.tts.t3.tfmr; tf.set_adapter(str(step))
        self._conds(mode, exaggeration, reference_path)
        parts, texts, anchor, anchored = [], chunks(text), [], False
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for k, c in enumerate(texts):
                if consistent and anchor and not anchored and sum(map(len, anchor)) / self.sr >= 2:
                    tmp = Path("data/tmp/anchor.wav"); tmp.parent.mkdir(exist_ok=True)
                    sf.write(tmp, np.concatenate(anchor), self.sr)
                    self.tts.prepare_conditionals(str(tmp), exaggeration=exaggeration)
                    self.tts.conds.t3.speaker_emb = self.spk.float(); anchored = True
                torch.manual_seed(seed + k)
                w = self.tts.generate(c, language_id="sw", exaggeration=exaggeration, cfg_weight=cfg_weight, temperature=temperature)
                w = w.squeeze(0).float().cpu().numpy()
                if not anchored: anchor.append(w)
                parts += [w, np.zeros(int(pause * self.sr), np.float32)]
        wav = np.concatenate(parts[:-1]) if parts else np.zeros(1, np.float32)
        return wav, {"seed": seed, "chunks": texts, "step": step, "mode": mode, "consistent": consistent}
