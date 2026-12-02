# DJ Afro TTS research dataset

This card documents a single-speaker speech corpus used in the DJ Afro TTS experiment. The corpus contains Kenyan Swahili and Sheng narration, with English code-switching and some Kikuyu in the source material. The audio and transcripts are held locally while distribution permissions are pending.

## Source and preparation

The project examined 12 narrated films listed in [`sources.csv`](../sources.csv). Training clips came from eight of those films. The pipeline separated vocal stems, matched speaker embeddings to the target narrator, trimmed clip boundaries and filtered damaged audio, other speakers and audible movie sounds. Separation and speaker filtering can leave residual audio.

Training transcripts came from manual corrections or agreement between a fine-tuned NeMo TDT system and a Swahili Whisper model. The build script normalizes text and spells out numbers. Manually skipped clips, including clips marked as Kikuyu, are excluded from training. Automatic transcripts may contain recognition and code-switching errors.

## Splits

- **Train** has 4,307 clips totaling 5.50 hours. Of these, 395 have manually corrected transcripts and 3,912 have automatic transcripts. Clips range from about 1.5 to 15 seconds.
- **Evaluation** has 44 clips totaling about 3.6 minutes, all with manual transcripts. These clips are held out by clip ID. The three source films in evaluation also appear in training. Three entries retain transcript text even though a reviewer marked them as unclear or possibly from another speaker.

The local JSONL manifests have `id`, `path`, `text`, `dur` (seconds) and `src` (`hand` or `auto`). See [`tts_build.py`](../scripts/tts_build.py) for the selection rules and [`model-card.md`](model-card.md) for the TTS evaluation.
