# Belarusian Whisper — `large-v3-turbo` fine-tuned for Belarusian ASR


Fine-tuning OpenAI's Whisper `large-v3-turbo` with **LoRA** to transcribe **Belarusian**, then packaging the result as a single **GGML** file that runs fully offline in [Handy](https://github.com/cjpais/Handy). 

Built in support of the Belarusian community and its linguistic heritage. Belarusian is a vulnerable language, increasingly supplanted by Russian in daily life, and well-supported speech tools for it remain scarce. This project is a small contribution toward closing that gap. It's under active development, and it's meant to be built on: use the model as-is, or take the code and pipeline as a foundation for your own fine-tuned Belarusian projects. Forks, contributions, and derivative work are all welcome.

---

## Results

**Fine-tuned `large-v3-turbo` + LoRA: 5.48% WER** on Common Voice 26.0 Belarusian test audio (200-clip eval set tracked during training; run the notebook's full-test pass for the definitive number over all ~16k test clips).

WER is computed with a Belarusian-aware text normalizer (lowercased, punctuation stripped, **apostrophe preserved** — it's a real Belarusian letter).


**Download the model:** [`Ingrid/whisper-large-v3-turbo-be` on Hugging Face](https://huggingface.co/lngrid2020/whisper-large-v3-turbo-be)

---

## What's in this repo

| File | Purpose |
|---|---|
| `notebooks/scenarioA_smoketest.ipynb` | Validates the **entire pipeline** end-to-end (data → train → eval → merge → GGML) on a cheap GPU using a tiny Fleurs dataset and 50 steps. Run this first. |
| `notebooks/scenarioA_final_h100.ipynb` | The real run: LoRA on the official Common Voice 26.0, 8000+ steps, tuned for an A100/H100, producing the shippable GGML model. |

The model **weights** live on Hugging Face, not in this repo (they're 0.6–1.6 GB). This repo is the **code and the story**.

---

## Using the model

The model ships as a whisper.cpp **GGML** `.bin`, so it works in any whisper.cpp-based app — locally, offline, no API.

### Handy (GUI, easiest)

1. Download `ggml-whisper-large-v3-turbo-be-f16.bin` (best quality) or `...-q5_0.bin` (smaller/faster) from the [Hugging Face repo](https://huggingface.co/<your-username>/whisper-large-v3-turbo-be).
2. Drop it into the app's models folder:
   - **Handy** (macOS): `~/Library/Application Support/com.pais.handy/models/`
3. Restart the app — the model appears in the model list (Handy shows it under **Custom Models**). Select it, set language to **Belarusian**, and transcribe.

### whisper.cpp CLI

```bash
brew install whisper-cpp        # or build from source
ffmpeg -i clip.mp3 -ar 16000 -ac 1 /tmp/clip.wav
whisper-cli -m ggml-whisper-large-v3-turbo-be-f16.bin -f /tmp/clip.wav -l be
```

### Transformers (Python)

```python
from transformers import pipeline
asr = pipeline("automatic-speech-recognition",
               model="lngrid2020/whisper-large-v3-turbo-be")
print(asr("clip.mp3", generate_kwargs={"language": "belarusian"})["text"])
```

---

## How it works

**Approach: LoRA, then merge.** Rather than full fine-tuning (which updates all 809M parameters), [LoRA](https://arxiv.org/abs/2106.09685) freezes the base model and trains tiny low-rank adapter matrices — far cheaper and faster. After training, the adapter is **merged back** into the base weights to produce a single standalone model, which is then converted to GGML. So the *training method* (LoRA) is decoupled from the *distribution format* (one self-contained file).

**Why `large-v3-turbo`?** It's the latest openly fine-tunable Whisper: the full 32-layer encoder of `large-v3` paired with a shallow 4-layer decoder (809M params). The turbo savings show up at inference time, which is what you want for a model people run locally.

### Key settings

| | |
|---|---|
| Base model | `openai/whisper-large-v3-turbo` |
| LoRA | r=32, alpha=64, dropout=0.05, targets `q_proj`,`v_proj` |
| Precision | base loaded in fp32, trained with bf16 autocast |
| Optimizer | AdamW, LR 1e-3, 200-step warmup |
| Steps | 8000 (~0.7 epoch of the 347k-clip train split) |
| Batch | 8–32 x grad-accum, gradient checkpointing |
| Hardware | single A100/H100 (also fits a 24 GB card) |

### Data

[Common Voice 26.0 — Belarusian](https://mozilladatacollective.com/) (CC0, released June 2026): ~1.37M validated clips / ~1,800 hours / 8,621 speakers. Training uses the official **train split** (347,708 clips); evaluation uses the official **test split**, so there's no speaker/sentence leakage between them. Sourced directly from Mozilla Data Collective via its Python SDK (the dataset was removed from Hugging Face in late 2025; community mirrors exist but are unofficial and out of sync).


---

## Credits & license

- **Base model:** [OpenAI Whisper](https://github.com/openai/whisper) (`large-v3-turbo`)
- **Data:** [Mozilla Common Voice 26.0](https://commonvoice.mozilla.org/) (Belarusian, CC0) via [Mozilla Data Collective](https://mozilladatacollective.com/)
- **Inference:** [whisper.cpp / ggml](https://github.com/ggml-org/whisper.cpp) by Georgi Gerganov
- **Inspiration:** the 2022 [`ales/whisper-small-belarusian`](https://huggingface.co/ales/whisper-small-belarusian) project, whose text normalizer and eval setup informed this work.

Model and code released under the **MIT License**. The training data is CC0; the model is free to use, share, and build on.

> **A note on scope:** this model was trained on Common Voice *read speech* (people reading sentences aloud), so it's strongest on clean, read-style audio. Noisy, far-field, or fast conversational speech is harder — improving robustness there would mean more varied training data and augmentation.
