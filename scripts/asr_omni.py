"""Omnilingual ASR (Meta) and msingiai Track B (an omniASR_LLM_300M_v2 fine-tune) on the benchmark clips.
Run with the omni venv:  .venv-omni/bin/python scripts/asr_omni.py [CARD ...]   -> data/asr/hyp/<name>.jsonl
LLM models get the Swahili language token (swh_Latn); CTC models ignore it."""
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("FAIRSEQ2_USER_ASSET_DIR", str(Path("data/models/omni_cards").resolve()))
import torch
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

NAMES = {"sauti_asr_track_b_preview": "sauti-track-b", "omniASR_LLM_300M_v2": "omni-llm-300m",
         "omniASR_LLM_1B_v2": "omni-llm-1b", "omniASR_CTC_1B_v2": "omni-ctc-1b"}
items = json.load(open("data/review/refs1.json"))["items"]
for card in sys.argv[1:] or list(NAMES):
    pipe = ASRInferencePipeline(model_card=card, device="cuda", dtype=torch.bfloat16)
    wav = lambda i: f"data/asr/wav16/{i['id']}.wav"
    pipe.transcribe([wav(items[0])], lang=["swh_Latn"], batch_size=1)          # warm-up, not timed
    with open(f"data/asr/hyp/{NAMES.get(card, card)}.jsonl", "w") as f:
        for i in items:
            torch.cuda.synchronize(); t = time.time()
            hyp = pipe.transcribe([wav(i)], lang=["swh_Latn"], batch_size=1)[0]
            torch.cuda.synchronize()
            f.write(json.dumps({"id": i["id"], "hyp": hyp.strip(), "secs": round(time.time() - t, 3)}, ensure_ascii=False) + "\n")
    print("ok", card, flush=True)
    del pipe; torch.cuda.empty_cache()
