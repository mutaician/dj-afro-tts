# DJ Afro TTS research dataset

This card documents a single-speaker speech corpus used in the DJ Afro TTS experiment. The corpus contains Kenyan Swahili and Sheng narration, with English code-switching and some Kikuyu in the source material. [Download the dataset on Hugging Face](https://huggingface.co/datasets/mutaician/dj-afro-tts-dataset).

## Source and preparation

The project examined 12 narrated films listed in [`sources.csv`](../sources.csv). Training clips came from eight of those films. The pipeline separated vocal stems, matched speaker embeddings to the target narrator, trimmed clip boundaries and filtered damaged audio, other speakers and audible movie sounds. Separation and speaker filtering can leave residual audio.

Training transcripts came from manual corrections or agreement between the fine-tuned NeMo TDT checkpoint `tdt-b3.nemo` and a Swahili Whisper model. The build script normalizes text and spells out numbers. Manually skipped clips, including clips marked as Kikuyu, are excluded from training. [Released NeMo ASR checkpoint](https://huggingface.co/mutaician/dj-afro-tts-asr)

## Known errors

Listening checks found clips with incorrect transcripts. Transcripts can omit words, substitute similar-sounding words, or misrepresent Sheng and switches between Swahili and English. Most training transcripts were generated automatically (3,912 of 4,307). Manually reviewed clips can still contain mistakes, and filtered audio may retain background sound or another speaker.

## Help correct the dataset

Known dataset problems (automatic transcripts, stripped pause commas, Kikuyu passages, numbers, hallucinated text) are tracked as [GitHub issues labelled `dataset`](https://github.com/mutaician/dj-afro-tts/issues?q=is%3Aopen+label%3Adataset).

If you spot a transcription or audio error, report the split (`train` or `validation`) and `clip_id` in the Hugging Face Community tab. For a transcript error, share the current text and your proposed correction. For a wrong speaker, background sound, or a cut-off word, note what you heard and the approximate timestamp if possible. [Report a dataset correction](https://huggingface.co/datasets/mutaician/dj-afro-tts-dataset/discussions)

## Splits

- **Train** has 4,307 clips totaling 5.50 hours. Of these, 395 have manually corrected transcripts and 3,912 have automatic transcripts. Clips range from about 1.5 to 15 seconds.
- **Public validation** has 41 clips totaling about 3.3 minutes, all with manual transcripts. The release excludes three clips from the original 44-clip evaluation manifest because they were marked unclear or possibly from another speaker. Validation clips are held out by clip ID. Their three source films also appear in training.

The public Parquet files contain embedded FLAC `audio`, `text`, `clip_id`, `duration_seconds`, and `transcript_source` (`manual` or `automatic`). See [`tts_build.py`](../scripts/tts_build.py) for the selection rules and [`model-card.md`](model-card.md) for the TTS evaluation.

## Release license

The dataset is released under CC BY-NC 4.0. Attribute the DJ Afro TTS dataset to Cian (mutaician) and credit DJ Afro as the narrator. [Creative Commons Attribution-NonCommercial 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
