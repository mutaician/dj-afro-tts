# DJ Afro TTS (experimental)

An experiment to build a text-to-speech voice that sounds like **DJ Afro**, the Kenyan movie narrator. He narrates
films in fast Swahili and Sheng, mixed with English and some Kikuyu. The aim is naturalness: his pace, energy,
pauses and code-switching, not only his timbre.

Most of this repo documents how the research corpus was built. The pipeline extracts the narration from film audio,
filters for clips with only the narrator speaking, and transcribes the clips for training.

The research code is available under the [MIT License](LICENSE). The dataset is released under CC BY-NC 4.0,
and the fine-tuned weights for the selected 3,000-step checkpoint are released under CC BY 4.0.
[Dataset on Hugging Face](https://huggingface.co/datasets/mutaician/dj-afro-tts-dataset) · [TTS model on Hugging Face](https://huggingface.co/mutaician/dj-afro-tts) · [ASR model on Hugging Face](https://huggingface.co/mutaician/dj-afro-tts-asr)

See the [dataset card](docs/dataset-card.md) and [model card](docs/model-card.md) for provenance, training and
evaluation.

**Want to help?** Known problems are tracked as [GitHub issues](https://github.com/mutaician/dj-afro-tts/issues):
wrong automatic transcripts (91% of the training text), missing pauses, the missing rolled "rrr", voice drift on long
text, and more. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the [good first issues](https://github.com/mutaician/dj-afro-tts/issues?q=is%3Aopen+label%3A%22good+first+issue%22).

## Status (Nov 2026)

| Stage | Result |
|---|---|
| Source films | 12 narrated films (`sources.csv`) |
| Clips of him (speaker-filtered, damaged source audio removed) | 5,391 clips, **7.0 h** |
| "Only him" clips (no actor voices or movie sound in the pauses) | 4,307 clips, **5.5 h**, used for TTS |
| ASR benchmark | 42 systems tested on 41 hand-transcribed clips |
| Fine-tuned ASR (`tdt-b3.nemo`, 440 hand-corrected training clips and 48 development clips) | **12.2% CER / 34.0% WER** on 41 held-out clips (Sauti base: 15.3% CER / 42.2% WER) |
| TTS run 1: Chatterbox Multilingual, T3 LoRA, 23 min | voice similarity 0.60 → 0.63 (real clips: 0.72); speech is intelligible |
| TTS run 2: + S3Gen flow fine-tune (75 min) + T3 LoRA r64 15k steps (90 min) | Best T3 checkpoint: **3,000 steps**. ECAPA cosine similarity: 0.73 with a reference clip, 0.81 without one (real clips: 0.72). |

Transcripts mix model output with hand corrections and still contain errors. Sheng and Kikuyu are hard for every
ASR model we tried.

## How it works

```
YouTube film ─► audio only ─► vocal stem ─► his speech turns ─► 2–15 s clips ─► "only him" filter ─► transcripts ─► TTS
  download.py    (yt-dlp)    separate.py    diarize.py,          select_afro.py   purity.py,          transcribe_all.py, tts_build.py
                             (Demucs)       embed.py             fix_edges.py     movie_clf.py,       hand correction,   tts_prep.py
                                            (pyannote, ECAPA)                     find_damage.py      ft_tdt.py          tts_train.py
                                                                                                                         s3gen_train.py
```

1. **Get his voice out of the film.** Demucs separates speech from music and effects, but the actors' dialogue
   stays in the vocal stem. Diarization (pyannote) and speaker embeddings (ECAPA) find the turns that match his voice.
2. **Clean the clips.** Clip edges are moved to quiet points so no clip starts or ends mid-word. Stretches where the
   YouTube upload itself is damaged (digital dropouts) are removed. Then every 10 ms of each clip is labelled as
   him, another voice, movie sound or quiet, and only clips that contain him alone are kept.
3. **Transcribe.** We benchmarked 42 ASR systems, fine-tuned the best open model (NeMo TDT 0.6B) on hand-corrected
   clips, and used it to draft transcripts for every clip. A clip's text is used for TTS only if it was hand-corrected
   or two different ASR models agree on it. Digits are spelled out as words (`numwords.py`).
4. **TTS.** The base model is [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox), which already
   supports Swahili. It has two stages, and both get fine-tuned:
   - **T3** (0.5B Llama, text → speech tokens) learns his rhythm and delivery. It's trained with LoRA.
   - **S3Gen** (speech tokens → audio) learns the sound of his voice. Its flow model gets a full fine-tune.

   Samples are rendered with and without a reference clip of him, to show how much of the voice the model itself
   has learned.

All of this runs on one RTX 5060 laptop GPU (8 GB).

## Script map (`scripts/`)

| Group | Scripts |
|---|---|
| Data | `download.py`, `separate.py`, `embed.py`, `diarize.py`, `overlap.py`, `select_afro.py`, `verify_voice.py`, `scale.sh` (adds new films end to end) |
| Clip cleaning | `fix_edges.py`, `find_damage.py`, `check_inside.py`, `purity.py`, `movie_clf.py`, `inspect_region.py` |
| ASR benchmark | `asr_hf.py`, `asr_nemo.py`, `asr_omni.py`, `asr_api.py`, `asr_download.py`, `asr_score.py`, `asr_*.sh`, `speed_test.sh`, `speed_score.py` |
| ASR fine-tune and transcripts | `transcribe_all.py`, `make_correct.py`, `ft_tdt.py`, `ft_sweep.sh` |
| TTS | `numwords.py`, `tts_build.py`, `tts_prep.py`, `tts_train.py`, `s3gen_train.py`, `tts_long.sh`, `tts_eval.py`, `tts_infer.py`, `tts_render.py`, `tts_page.py`, `tts_play.py` |
| Review UI | `review.py`: a small local web page for listening tests and hand correction. Answers are saved as you go. |

Each script's docstring at the top gives its exact usage, inputs and outputs.

## Setup

There are three Python environments, because the libraries pin conflicting versions:

| Env | Used for | Setup |
|---|---|---|
| main (Python 3.12) | data pipeline, most ASR, review pages | `uv sync` |
| `.venv-tts` (Python 3.11) | Chatterbox training and inference | `uv venv -p 3.11 .venv-tts && uv pip install --python .venv-tts/bin/python chatterbox-tts==0.1.7 peft==0.22.0 "setuptools<81"`, then install PyTorch and torchaudio 2.9.1 from the cu128 index for RTX 50-series GPUs |
| NeMo venv | NeMo ASR (benchmark, `ft_tdt.py`, `tts_eval.py asr`) | A separate NeMo 2.x environment. Some ASR scripts reference the original machine's paths, local model files and the companion `asr-models-test/nemo_worker.py`. |

The NeMo scripts find the local `asr-models-test` companion project through `scripts/paths.py` (Python) and `scripts/paths.sh` (shell). They default to the original author's checkout, so existing setups need no change. On another machine, set the root once before running them:

```sh
export ASR_MODELS_ROOT=/path/to/asr-models-test
```

This overrides both the Python `ASR_ROOT` and the shell `ASR_MODELS_ROOT`, including the NeMo venv path and local model directories.

Other requirements:
- `ffmpeg` and `yt-dlp` on PATH.
- A Hugging Face token for pyannote.
- API keys in `.env` only for `asr_api.py`. `.env` is gitignored.

Original pipeline order. Reproducing the reported results requires the source audio, original manual annotations and local ASR dependencies.

```bash
bash scripts/scale.sh <video ids>                                         # download and extract clips
uv run python scripts/fix_edges.py && uv run python scripts/find_damage.py && uv run python scripts/purity.py
uv run python scripts/transcribe_all.py ...                              # drafts, then hand-correct with make_correct.py + review.py
python3 scripts/tts_build.py && .venv-tts/bin/python scripts/tts_prep.py
bash scripts/tts_long.sh                                                 # S3Gen + T3 fine-tune
python3 scripts/tts_page.py cb2 && uv run python scripts/review.py data/review/tts_cb2.json --port 8796
```

## Use and ethics

This research studies a recognizable voice. Use recordings you have permission to process, and obtain the
speaker's permission before training or distributing a model of their voice. The code license covers the software
and its documentation. The dataset and model cards describe the terms and attribution for the released artifacts.
