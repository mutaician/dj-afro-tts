# DJ Afro TTS research model

This experimental Swahili text-to-speech model adapts [Chatterbox Multilingual](https://huggingface.co/ResembleAI/chatterbox) to the rhythm and delivery of Kenyan narrator DJ Afro. [Download the weights and see the inference example on Hugging Face](https://huggingface.co/mutaician/dj-afro-tts).

The Hugging Face model card has three synthetic audio samples, including the same line generated with and without a voice reference. [Listen to checkpoint 3,000](https://huggingface.co/mutaician/dj-afro-tts#listen-to-checkpoint-3000)

## Training and checkpoint

The experiment fine-tuned the S3Gen flow model, then trained a rank-64 T3 LoRA adapter for 15,000 steps. The training corpus contains 4,307 clips with about 5.5 hours of speech. See the [dataset card](dataset-card.md) for its provenance and transcript quality.

**The selected checkpoint is `cb2/lora_3000`, at 3,000 T3 steps.** It pairs with the final S3Gen flow checkpoint `sg1/flow_15344.pt` and two mean speaker-conditioning tensors, `spk_mean.pt` and `xv_mean.pt`. The adapter consists of `adapter_config.json` and `adapter_model.safetensors`. Inference also loads the upstream Chatterbox Multilingual base model.

## Evaluation and limitations

The experiment measured intelligibility using character error rate (CER) from the fine-tuned NeMo ASR system and voice similarity using cosine similarity of ECAPA speaker embeddings. The saved comparison at step 3,000 used 12 matched clips.

- **With a voice reference** had 7.7% CER and 0.730 cosine similarity.
- **Without a voice reference** had 7.7% CER and 0.815 cosine similarity.
- **Original clips** had 12.6% CER and 0.722 cosine similarity.

One clip in those 12 was marked unclear or possibly from another speaker. Excluding it gives 7.8%, 7.9% and 11.2% CER, and 0.731, 0.816 and 0.732 cosine similarity, respectively. The source films also appear in training. The ASR and embedding scores measure properties of these samples under the chosen evaluators. Human listening is needed to assess naturalness and resemblance.

The model was built for research on narration, rhythm and code-switching. Intelligibility and consistency can vary with the text and seed, especially for long passages and mixed-language phrases. Synthetic speech should be clearly identified and should respect the speaker's consent.

## Release license

The project's fine-tuning contributions and released conditioning tensors are under CC BY 4.0. Attribute DJ Afro TTS to Cian (mutaician) and credit DJ Afro as the narrator. The underlying Chatterbox material retains its MIT license. [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) · [Chatterbox license](https://github.com/resemble-ai/chatterbox/blob/master/LICENSE)
