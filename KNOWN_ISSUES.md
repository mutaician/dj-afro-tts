# Known issues and how to help

DJ Afro TTS is an early research project. Everything below is a known problem that anyone can pick up. Issues marked
**good first issue** need no GPU and little setup.

To take one, open an issue or a pull request that names it, for example "Fixes D1". Dataset corrections can also go
straight to the [dataset's Community tab](https://huggingface.co/datasets/mutaician/dj-afro-tts-dataset/discussions).

Contents: [Dataset](#dataset) · [Audio cleaning](#audio-cleaning) · [TTS model](#tts-model) ·
[ASR model](#asr-model) · [Reproducibility and tooling](#reproducibility-and-tooling)

---

## Dataset

The training set has **4,307 clips (5.5 h)**. Only **395 transcripts were corrected by hand. The other 3,912 (91%) are
automatic** and contain errors. This is the biggest weakness in the project, and the most useful place to help.

### D1. Automatic transcripts are wrong in places · good first issue

**What:** the automatic text comes from the fine-tuned NeMo TDT model (`tdt-b3.nemo`). Its error rate on held-out DJ
Afro clips is **12.2% CER and 34% WER**, so roughly one word in three is wrong somewhere. A clip was kept only when a
second model (a Swahili Whisper fine-tune) agreed with it within 30% CER (`AGREE` in `scripts/tts_build.py`).
Agreement shows both models heard something similar. It does not mean either was right, and both models make the
same mistakes on Sheng and on English inside Swahili.

**Typical errors:**
- Sheng slang turned into the nearest standard Swahili word.
- Words merged or split (`mtazamaji` / `mteza maji`).
- Dropped short words.
- English words spelled the Swahili way.
- Names of characters and actors garbled.

**How to help:** listen to clips in the Hugging Face dataset viewer. Wherever `transcript_source` is `automatic`, post
the `clip_id`, the current text and your correction in the Community tab. Even 50 corrected clips improve the next
model. A review tool for doing this in batches is T1 under [Reproducibility and tooling](#reproducibility-and-tooling).

### D2. His pauses (commas) were removed from all training text · good first issue

**What:** DJ Afro's style relies on dramatic pauses. Hand correctors marked them with commas, but `norm()` in
`scripts/tts_build.py` strips all punctuation. As a result the model never saw a pause marker, and could only learn
pauses from the audio. `scripts/tts_infer.py` strips punctuation at inference too, so typing a comma does nothing.

**How to help:** keep `,` `.` `?` `!` in `tts_build.py` and `tts_infer.py`, rebuild, retrain, and compare pauses by
ear. The automatic transcripts have almost no punctuation. A punctuation-restoration step for them is a second,
harder task.

### D3. Kikuyu and other-language clips

**What:** he sometimes speaks Kikuyu. Clips the hand correctors marked as Kikuyu were dropped. Automatic transcripts
for unmarked Kikuyu passages are nonsense Swahili, because the ASR model only knows Swahili and English.

**How to help:** if you speak Kikuyu, flag or transcribe these clips. Detecting them automatically (language ID per
clip) would also help.

### D4. Numbers are spelled out by rule

**What:** digits are converted to words with `scripts/numwords.py`. It writes Swahili by default and English when a
neighbouring word is English. It can pick the wrong language, and it can't know how he actually said a number
(`elfu mbili ishirini na nne` vs `twenty twenty-four`).

**How to help:** check clips containing numbers against the audio. `numwords.py` has small, self-contained rules,
so it is a good place to start.

### D5. Hallucinated text

**What:** Whisper-family models sometimes write fluent Swahili that was never said, especially over music or
silence. The agreement filter removes most of it, but not all.

**How to help:** flag clips whose text is much longer than the speech, or that describe things he doesn't say.

### D6. The hand corrections have errors too

**What:** the 395 hand-corrected clips were done by one person, at speed, with Sheng and Kikuyu they didn't always
understand. Some were later found to be wrong.

**How to help:** a second listen on hand-corrected clips counts as much as a first listen on automatic ones.

---

## Audio cleaning

### A1. Some clips still contain movie sound or another voice

**What:** the "only him" filter (`scripts/purity.py`, `scripts/movie_clf.py`) labels every 10 ms of every clip as him,
another voice, movie sound or quiet. In a blind listening test, about **80% of clips it kept were truly clean**. Most
of the leftovers are short movie sounds at the start or end of a clip. The movie-scene classifier reaches 0.89 AUC
(leave-one-film-out). It's useful, but not perfect.

**How to help:** trim clip edges where `purity.py` finds non-speech sound, try a better separator than Demucs
`htdemucs_ft` (for example a BS-RoFormer model), or report noisy `clip_id`s.

### A2. Short clips can start or end mid-word

**What:** edges were moved to the nearest quiet point (within 0.2 s, in `scripts/fix_edges.py`), but very fast speech
has no quiet point, so some clips still cut a word.

### A3. Damaged source uploads

**What:** some YouTube uploads have digital dropouts (short stretches of exact silence). `scripts/find_damage.py`
removed 34 clips from the worst stretches, but its thresholds were tuned on one film.

---

## TTS model

### M1. The rolled "rrr" is missing

**What:** DJ Afro's trilled, rolled R is part of his signature, and the model doesn't produce it. The likely causes
are that the S3Gen flow (the stage that makes the sound) trained for only 75 minutes, and that the 25 Hz speech
tokens may smear a fast trill.

**How to help:** train `scripts/s3gen_train.py` longer, then compare the same sentences. Checking whether the
S3 tokenizer can represent a trill at all would settle the second cause.

### M2. The voice drifts on long text

**What:** long text is generated in parts of about 180 characters (`chunks()` in `scripts/tts_infer.py`), because
training clips are at most 15 s. Without a reference clip, each part could sample a slightly different voice. The
current fix (`consistent=True`) re-uses the first part's audio as the reference for the rest, which helps a little.
Measured voice similarity between parts rose from 0.70–0.78 to 0.74–0.79.

**How to help:** train on longer stretches by joining neighbouring clips from the same film, or carry context
across parts.

### M3. No held-out loss during training

**What:** `scripts/tts_train.py` and `scripts/s3gen_train.py` log only training loss. Checkpoints were judged by ear
and by ASR error on 12 sentences, which is too few to pick a checkpoint reliably. By ear, later checkpoints (9k–15k
steps) learned his pauses even though the ASR error rose.

**How to help:** add a validation loss on the `validation` split, and a larger listening and evaluation set.

### M4. Hallucination with a reference clip at later checkpoints

**What:** with a voice reference, checkpoints 12,000 and 15,000 sometimes add words or sounds that aren't in the
text. Without a reference they behave better.

### M5. Speaking rate and energy

**What:** generated speech runs about 20% shorter than his real clips of the same sentence, so it is faster or has
fewer pauses (see D2). The `exaggeration` ("energy") setting was fixed at 0.5 during training, so other values
were never seen in training.

### M6. Evaluation measures are weak proxies

**What:** voice similarity (ECAPA cosine) rates the no-reference output (0.81) *above* real clips (0.72), because
real clips carry film noise. ASR error penalises his real pauses. There is no naturalness or "sounds like him" score
beyond listening.

**How to help:** a small blind listening test protocol, or a better automatic measure (UTMOS, a speaker-verification
model that is robust to noise).

---

## ASR model

### R1. Sheng and code-switching

**What:** the fine-tuned ASR model (`tdt-b3`, 12.2% CER) still makes most of its errors on Sheng words and English
inside Swahili. It was trained on only about 440 hand-corrected clips.

**How to help:** corrected transcripts (D1) are also ASR training data, so every correction improves both models.

### R2. Digits vs words

**What:** the NeMo model writes numbers as digits ("miaka 20"), and Whisper models write words. Scoring compares
them as different strings. See D4.

---

## Reproducibility and tooling

### T1. A correction tool for contributors · good first issue

**What:** `scripts/review.py` is a local listening and correction page, but it reads the local `data/` folder.
A version that loads clips from the Hugging Face dataset and exports corrections as a file (or opens a
Community post) would let anyone help with D1.

### T2. Hard-coded paths · good first issue

**What:** 9 places in `scripts/` still point to `/home/mutaician/...`, mostly the NeMo environment and the local
ASR model folder. Replace them with settings (environment variables or a config file).

### T3. Three Python environments

**What:** the pipeline, Chatterbox and NeMo need conflicting library versions, so there are three environments.
Chatterbox also needed a torch override for RTX 50-series GPUs. A tested setup script, or a container, would help
newcomers.

### T4. Tests

**What:** there are no automated tests. `numwords.py` and the text normalisation in `tts_build.py` and
`tts_infer.py` are easy places to start.
