"""Fetch the open / msingiai ASR checkpoints used in the benchmark into the HF cache (only the files inference needs)."""
from huggingface_hub import snapshot_download
CFG = ["*.json", "*.txt", "*.model", "*.md"]
JOBS = {
    "openai/whisper-large-v3": CFG + ["model.safetensors"],
    "openai/whisper-large-v3-turbo": CFG + ["model.safetensors"],
    "facebook/mms-1b-all": CFG + ["model.safetensors", "adapter.swh.safetensors"],
    "facebook/seamless-m4t-v2-large": CFG + ["model-0000*.safetensors", "model.safetensors.index.json", "*.model"],
    "msingiai/sauti-asr": None,
    "msingiai/sauti-asr-track-b-preview": None,
}
for r, pat in JOBS.items():
    p = snapshot_download(r, allow_patterns=pat, max_workers=4)
    print("ok", r, p, flush=True)
