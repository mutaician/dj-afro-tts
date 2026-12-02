"""Transcribe the benchmark clips with transformers models (Whisper family, MMS, SeamlessM4T v2).

  uv run python scripts/asr_hf.py MODEL [MODEL ...]      (names: see SYSTEMS)   -> data/asr/hyp/<MODEL>.jsonl
Clips come from data/review/refs1.json (the reference-transcript page), so hypotheses can be made before references exist.
Each line: {"id", "hyp", "secs"} (secs = decode time for that clip, model load excluded).
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ASR_ROOT  # noqa: E402

import librosa, torch

LOCAL = ASR_ROOT / "models"
# name: (family, checkpoint, settings)
SYSTEMS = {
    "sauti-asr-v2.3":       ("whisper", LOCAL / "sauti-asr-v2.3", {"language": None, "repetition_penalty": 1.15}),
    "sauti-asr-v2.2":       ("whisper", LOCAL / "sauti-asr-v2.2", {"language": None, "repetition_penalty": 1.15}),
    "sauti-asr-v1":         ("whisper", "msingiai/sauti-asr", {"language": None, "repetition_penalty": 1.15}),
    "paza-turbo":           ("whisper", LOCAL / "paza-whisper-large-v3-turbo", {"language": "sw", "repetition_penalty": 1.15, "suppress": list(range(51866, 51871))}),  # block its added <|kik|>..<|kln|> tokens
    "whisper-large-v3":     ("whisper", "openai/whisper-large-v3", {"language": "sw"}),
    "whisper-large-v3-turbo": ("whisper", "openai/whisper-large-v3-turbo", {"language": "sw"}),
    "mms-1b-all":           ("mms", "facebook/mms-1b-all", {}),
    "seamless-m4t-v2":      ("seamless", "facebook/seamless-m4t-v2-large", {}),
    # Swahili CTC fine-tunes already in the HF cache
    "w2v-bert-swahili":     ("ctc", "badrex/w2v-bert-2.0-swahili-asr", {}),
    "xlsr-mvc-swahili":     ("ctc", "eddiegulay/wav2vec2-large-xlsr-mvc-swahili", {}),
    "xlsr-swahili-akash":   ("ctc", "Akashpb13/Swahili_xlsr", {}),
    # round 2: Hub search for Swahili / Kenyan fine-tunes (2026-11-23)
    "buzzasr-swahili":      ("whisper", "BuzzASR/swahili", {"language": "sw", "legacy": True}),
    "geopoll-sw-turbo":     ("whisper", "ksiminyu/whisper-large-v3-turbo-finetuned-geopoll-sw", {"language": "sw", "proc": "openai/whisper-large-v3-turbo"}),
    "cdli-afrivoice-v3":    ("whisper", "cdli/whisper-large-v3-swahili-afrivoice-cv", {"language": "sw"}),
    "sunbird-salt-v3":      ("whisper", "jq/whisper-large-v3-salt-plus-xog-myx-kin-swa", {"language": "sw"}),
    "rafatk-v2-swahili":    ("whisper", "RafatK/Whisper_Largev2-Swahili-Decodis_Comb_FT", {"language": "sw", "legacy": True}),
    "sunflower-51":         ("whisper", "Sunbird/SunflowerASR-51-african-languages", {"language": "sw"}),
    "xlsr-400h-swahili":    ("ctc", "Alvin-Nahabwe/wav2vec2-xls-r-300m-CV_Fleurs_AMMI_ALFFA-sw-400hrs-v1", {}),
    # round 3: 13 more Hub Swahili fine-tunes
    "cdli-kenyan-nonstd-v3": ("whisper", "cdli/whisper-large-v3_finetuned_kenyan_swahili_nonstandard_speech_v1.0", {"language": "sw"}),
    "voxlingua-sw-v3":      ("whisper", "ksiminyu/whisper-large-v3-finetuned-voxlingua-sw", {"language": "sw", "proc": "openai/whisper-large-v3"}),
    "leophill-sw-rw-turbo": ("whisper", "leophill/whisper-large-v3-turbo-sw-kinyarwanda", {"language": "sw"}),
    "ndizi-fleurs-turbo":   ("whisper", "smutuvi/finetuning-whisper-large-v3-turbo-swahili-ablation_ndizi_FLEURS", {"language": "sw"}),
    "alphaedge-swh-turbo":  ("whisper", "alphaedge-ai/whisper-large-v3-turbo-swh-32768", {"language": "sw"}),
    "zelyanoth-sw-turbo":   ("whisper", "Zelyanoth/whisper-large-v3-turbo-swahili", {"language": "sw", "proc": "openai/whisper-large-v3-turbo"}),
    "asr-africa-small-200h": ("whisper", "asr-africa/whisper-small-CV_Fleurs_AMMI_ALFFA-sw-200hrs-v2", {"language": "sw", "legacy": True}),
    "mms-geopoll-sw":       ("ctc", "ksiminyu/mms-1b-l1107-finetuned-geopoll-sw", {"proc": "facebook/mms-1b-all"}),
    "mms-mcv-sw":           ("ctc", "ksiminyu/mms-1b-all-finetuned-mcv-sw", {"proc": "facebook/mms-1b-all"}),
    "xlsr-1b-sw":           ("ctc", "AntonyG/fine-tune-wav2vec2-large-xls-r-1b-sw", {}),
    "xlsr-cv16-sw":         ("ctc", "smutuvi/wav2vec2-large-xlsr-sw-common-voice-16", {}),
    "w2v-bert-cv16-sw":     ("ctc", "smutuvi/w2v-bert-2.0-swahili-colab-CV16.0_5epochs", {}),
    "xlsr-300m-chituyi":    ("ctc", "Chituyi/wav2vec2-swahili-xlsr-sw300m-asr", {}),
}
DEV = "cuda"
DT = torch.bfloat16


AUDIO = os.environ.get("ASR_AUDIO")            # optional: dir of <id>.wav to use instead of the clips (e.g. slowed copies)
OUTDIR = Path(os.environ.get("ASR_OUT", "data/asr/hyp"))


def clips():
    spec = json.load(open("data/review/refs1.json"))
    return [(i["id"], f"{AUDIO}/{i['id']}.wav" if AUDIO else i["audio"][0]["src"]) for i in spec["items"]]


def load(fam, ck, cfg=None):
    ck, pr = str(ck), (cfg or {}).get("proc")
    if fam == "whisper":
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        return WhisperProcessor.from_pretrained(pr or ck), WhisperForConditionalGeneration.from_pretrained(ck, torch_dtype=DT, device_map=DEV).eval()   # straight to GPU: low system RAM
    if fam == "mms":
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        p = AutoProcessor.from_pretrained(ck, target_lang="swh")
        m = Wav2Vec2ForCTC.from_pretrained(ck, target_lang="swh", ignore_mismatched_sizes=True).to(DEV).eval()
        return p, m
    if fam == "ctc":
        from transformers import AutoFeatureExtractor, AutoModelForCTC, AutoProcessor, AutoTokenizer, Wav2Vec2Processor
        if pr:   # repo ships a tokenizer but no feature-extractor config: borrow the base model's
            p = Wav2Vec2Processor(feature_extractor=AutoFeatureExtractor.from_pretrained(pr), tokenizer=AutoTokenizer.from_pretrained(ck))
        else:
            try: p = AutoProcessor.from_pretrained(ck)
            except ImportError:   # repo ships an n-gram LM decoder (needs kenlm); use plain greedy CTC like the others
                p = Wav2Vec2Processor.from_pretrained(ck)
        return p, AutoModelForCTC.from_pretrained(ck).to(DEV).eval()
    if fam == "seamless":
        from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText
        return AutoProcessor.from_pretrained(ck), SeamlessM4Tv2ForSpeechToText.from_pretrained(ck, torch_dtype=DT).to(DEV).eval()


@torch.no_grad()
def decode(fam, p, m, x, cfg):
    if fam == "whisper":
        f = p(x, sampling_rate=16000, return_tensors="pt").input_features.to(DEV, DT)
        kw = {"task": "transcribe", "max_new_tokens": 200}
        if cfg.get("legacy"):   # old checkpoints whose generation_config predates the language/task API:
            # feed <|startoftranscript|><|sw|><|transcribe|><|notimestamps|> as the decoder prompt via the plain generate()
            from transformers import GenerationMixin
            t = p.tokenizer.convert_tokens_to_ids
            pre = torch.tensor([[t("<|startoftranscript|>"), t(f"<|{cfg.get('language') or 'sw'}|>"), t("<|transcribe|>"), t("<|notimestamps|>")]], device=DEV)
            out = GenerationMixin.generate(m, input_features=f, decoder_input_ids=pre, max_new_tokens=200,
                                           repetition_penalty=cfg.get("repetition_penalty", 1.0))
            return p.batch_decode(out, skip_special_tokens=True)[0].strip()
        if cfg.get("language"): kw["language"] = cfg["language"]
        if cfg.get("repetition_penalty"): kw["repetition_penalty"] = cfg["repetition_penalty"]
        if cfg.get("suppress"): kw["suppress_tokens"] = list(m.generation_config.suppress_tokens or []) + cfg["suppress"]
        return p.batch_decode(m.generate(f, **kw), skip_special_tokens=True)[0].strip()
    if fam == "mms":
        v = p(x, sampling_rate=16000, return_tensors="pt").input_values.to(DEV)
        return p.decode(m(v).logits.argmax(-1)[0]).strip()
    if fam == "ctc":
        inp = p(x, sampling_rate=16000, return_tensors="pt").to(DEV)
        return p.batch_decode(m(**inp).logits.argmax(-1))[0].strip()
    if fam == "seamless":
        inp = p(audio=x, sampling_rate=16000, return_tensors="pt").to(DEV)
        inp["input_features"] = inp["input_features"].to(DT)
        return p.decode(m.generate(**inp, tgt_lang="swh")[0], skip_special_tokens=True).strip()


def main(names):
    out_dir = OUTDIR; out_dir.mkdir(parents=True, exist_ok=True)
    C = clips()
    for name in names:
        fam, ck, cfg = SYSTEMS[name]
        p, m = load(fam, ck, cfg)
        decode(fam, p, m, librosa.load(C[0][1], sr=16000)[0], cfg)   # warm-up, not timed
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for cid, path in C:
                x, _ = librosa.load(path, sr=16000)
                torch.cuda.synchronize(); t = time.time()
                hyp = decode(fam, p, m, x, cfg)
                torch.cuda.synchronize()
                f.write(json.dumps({"id": cid, "hyp": hyp, "secs": round(time.time() - t, 3)}, ensure_ascii=False) + "\n")
        print("ok", name, flush=True)
        del m; torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or list(SYSTEMS))
