# Contributing

DJ Afro TTS is an early research project and has plenty of rough edges. Help is welcome with the data, the models
and the tooling.

## Where to start

Known problems are tracked as [GitHub issues](https://github.com/mutaician/dj-afro-tts/issues), labelled by area:
`dataset`, `audio`, `tts`, `asr` and `tooling`.

- **New here?** Start with the [good first issues](https://github.com/mutaician/dj-afro-tts/issues?q=is%3Aopen+label%3A%22good+first+issue%22).
  None of them need a GPU.
- **The biggest need is transcripts.** 91% of the training text was transcribed automatically and has errors
  ([#1](https://github.com/mutaician/dj-afro-tts/issues/1)). Every correction improves both the TTS and the ASR model.
- **Found a new problem?** Open an issue: what you saw, where (`clip_id`, script, checkpoint) and how to reproduce it.

## Correcting the dataset

You don't need to clone anything to fix a transcript.

1. Listen to a clip in the [dataset viewer on Hugging Face](https://huggingface.co/datasets/mutaician/dj-afro-tts-dataset).
2. Post the split (`train` or `validation`), the `clip_id`, the current text and your correction in the
   [Community tab](https://huggingface.co/datasets/mutaician/dj-afro-tts-dataset/discussions).
3. For a wrong speaker, background sound or a cut-off word, describe what you heard, with an approximate timestamp.

`transcript_source` is `automatic` for machine transcripts and `manual` for hand-corrected ones. Both can be wrong.

Transcription conventions:
- Write what he says, as he says it, including Sheng and English words.
- Write numbers as words, the way he says them.
- Mark his pauses with commas.

## Code changes

1. Open an issue first, or comment on an existing one, so two people don't work on the same thing.
2. Keep pull requests focused on one issue, and write `Fixes #N` in the description.
3. For a model change, say how you checked it: listening notes, ASR error, voice similarity, or a before/after sample.

Setup is in the [README](README.md#setup). The pipeline, Chatterbox and NeMo each need their own Python
environment ([#20](https://github.com/mutaician/dj-afro-tts/issues/20)).

## Audio and voice

The dataset and model are released for research. Synthetic speech must be labelled as AI-generated. Don't use the
model to impersonate DJ Afro or to make him appear to say things he didn't. Chatterbox adds an inaudible watermark
to generated audio; don't remove it.
