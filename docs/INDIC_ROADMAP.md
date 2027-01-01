# Indic language roadmap for Sloth

This note records what was verified on 1 January 2027 for covering the 22 scheduled Indian languages on-device. Models and datasets below were checked on Hugging Face, the TinyASR model card, or the files downloaded into this VM. Heavy training was not run here: the machine has 4 CPU cores, no GPU, and about 5 GB of free RAM.

## What Sloth can run today

The C11 engine loads Zipformer2 `.tzf` files. It rejects Zapformer (`arch=1` / `"zapformer"`).

| Pack | Arch | Uncompressed size | Languages in the file | Sloth C engine |
|---|---|---:|---|---|
| `hi-mr-ur.tzf` | Zipformer TZF6 | 42.9 MB | `hi`, `hi-Deva`, `mr`, `mr-Deva`, `ur` | Loads and transcribes |
| `bn.tzf` | Zapformer TZF7 | 40.1 MB | `bn` | Pack validates; load fails |
| `gu-bn-pa-si-or-as.tzf` | Zapformer TZF7 | 42.8 MB | `gu`, `bn`, `pa`, `si`, `or`, `as` | Pack validates; load fails |
| `ta-te-kn-ml.tzf` | Zapformer TZF7 | 43.3 MB | `ta`, `te`, `kn`, `ml` | Pack validates; load fails |
| `tinylid.bin` | TLID v1 | 4.4 MB | 78 languages + `other` | Header probe only |

The 12 languages named as currently available are therefore present as TinyASR packs, but only Hindi, Marathi, and Urdu run in this C engine until a Zapformer backend lands.

## Measurements on this VM

Hardware: x86_64 AVX2, 4 threads available, 2 used. Audio: FLEURS test clips (CC-BY), IEEE-float WAVs converted to PCM16 for the upstream helper. These are small samples, not full FLEURS.

### Zipformer Hindi / Marathi / Urdu

| Engine | Lang | Clips | Mean WER | Notes |
|---|---|---:|---:|---|
| Upstream TinyASR v10, beam 4 | `hi` | 8 | 8.8% | Peak RSS 83–108 MB with Silero VAD |
| Sloth C11, beam 4 | `hi` | 8 | 47.0% | Peak RSS 55 MB; repeated syllables |
| Sloth C11, beam 4 | `hi-Deva` | 8 | 49.7% | Same stutter; danda punctuation |
| Upstream TinyASR, beam 4 | `mr` | 4 | 14.5% | |
| Sloth C11, beam 4 | `mr` | 4 | 40.6% | |
| Sloth C11, beam 4 | `ur` | 4 | 73.3% | |

Published TinyASR FLEURS numbers on the model card are Hindi 10.4 / 3.9 WER/CER, Marathi 18.2 / 5.5, Urdu 13.1 / 4.6. The upstream sample is in that range. The C port currently is not: the same Hindi clip that upstream writes as `मनोविज्ञान सहित विज्ञान के सभी मामलों पर अस्तुस्त के विचारों को स्वीकार किया जाता है.` comes out of Sloth with repeated pieces (`विवि वि विज्ञान`). Pack support does not fix that decoder gap.

### Zapformer packs through upstream TinyASR

| Lang | Clips | Mean WER | RTFx | Peak RSS |
|---|---:|---:|---:|---:|
| `bn` | 6 | 3.4% | 12–20× | ~97–111 MB |
| `ta` | 4 | 4.8% | 20–22× | ~75–109 MB |

Published TinyASR FLEURS: Bengali 14.4 / 4.6, Tamil 25.0 / 8.2. The six Bengali clips happened to be easy; this is not a full-set score.

### Language ID (`tinylid`)

`tinylid.bin` is 4,443,098 bytes, Whisper-tiny encoder, 4 layers, width 384, 79 classes. Load is ~29 ms and ~30 MB RSS. Fast-mode predict on 5–20 s clips took 47–320 ms.

| Speech | Correct / clips | Misses |
|---|---|---|
| Hindi | 7/8 | one clip called Tajik |
| Bengali | 6/6 | |
| Nepali | 5/6 | one clip called Indonesian |
| Tamil | 4/4 | |
| Urdu | 4/4 | Hindi was often second |
| English | 4/4 | plus JFK at p=0.89 |
| Marathi | 2/4 | Finnish, Telugu |

tinylid covers `as bn gu hi kn ml mr ne or pa si ta te ur`. It does **not** list Bodo, Dogri, Kashmiri, Konkani, Maithili, Manipuri, Sanskrit, Santali, or Sindhi. Those need a new LID head or a fallback to `other`.

### Hinglish / dual script

The Hindi pack already has two output modes:

- `hi`: Hindi in Devanagari, English words may stay in Latin.
- `hi-Deva`: force Devanagari, including loanwords.

On FLEURS Hindi clip `18194643634199893480.wav` (reference writes skiing/hiking in Devanagari):

- Upstream `hi-Deva`: `स्कीइंग मार्ग को एक हाइकिंग मतलब लंबी पैदल यात्रा मार्ग जैसा ही सोचें।`
- Upstream `hi` on a nearby clip used Latin `Skiing` / `hiking`.
- Sloth `hi` wrote Latin fragments (`Sking`, `hiking`) plus stutter.
- Sloth `hi-Deva` stayed in Devanagari (`स्कीइंग`, `हाइंग`) plus stutter.

Recommended host policy: run tinylid, then pick `hi` when the user wants mixed Latin English and `hi-Deva` when the keyboard is pure Devanagari. A true Hinglish model still needs code-mixed training data; FLEURS Hindi is read speech, not conversational Hinglish.

## Why IndicConformer is not a drop-in TZF model

AI4Bharat IndicConformer covers all 22 languages (MIT). The multilingual checkpoint is 600M parameters. Each monolingual NeMo model is Conformer-Large, about 120M parameters. Those graphs are CTC+RNNT Conformers, not Zipformer2/Zapformer, so they cannot be rewritten into `.tzf` without retraining. int8 exports cited by later on-device reports are about 138 MB, above the TinyASR ~40 MB budget. This VM did not download the gated NeMo checkpoints or run NeMo.

Indic-Transcribe (`bodhan-ai/indic-transcribe-core` / `flex`) covers the 22 languages plus English and reports code-mix and LID, but the Core checkpoint is 1.2B parameters and 4.6 GB. That is a server model, not a low-end phone pack.

## Conversion / training pipeline that can produce new TZF packs

TinyASR publishes the training tree on `TelegramMessenger/TinyASR`:

1. Prepare 16 kHz JSONL cuts (`train/prepare_cuts.py`).
2. Keep the pack tokenizer when fine-tuning; train SentencePiece blocks for a new language (`train/train_tokenizer.py`).
3. Fine-tune a float32 Zapformer or Zipformer checkpoint (`train/finetune.sh`) on CUDA + icefall + k2.
4. Average cooldown checkpoints, run INT4 QAT, export `.tzf.gz` (`train/qat_and_export.sh` or `train/support/export_tzf2.py`).
5. Wrap the runtime file with `tools/make_langpack.py`.

That path needs a GPU. It was not executed here.

A second backend is the realistic near-term route for the ten missing languages: keep TZF for TinyASR packs, and add an optional ONNX/sherpa or Cactus runtime for Shruti or IndicConformer. Shruti publishes ~29.7 MB Apache-2.0 models for all 22 languages, including the ten missing ones, with English code-mix. Those files are not TZF.

## Datasets and licences

| Dataset | Languages | Licence | Notes |
|---|---|---|---|
| [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) | all 22 scheduled languages | CC-BY-4.0 | Gated on Hugging Face; 23.7k hours collected, 11.2k transcribed as of the card update |
| [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) | bn gu kn hi ml mr or pa sa ta te ur | CC0 packaging; source text from IndicCorp | 1,684 hours; includes Sanskrit, not the other missing languages |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | as bn gu hi kn ml mr ne or pa sd ta te ur | CC-BY | No Bodo, Dogri, Kashmiri, Konkani, Maithili, Manipuri, Sanskrit, Santali |
| TinyASR training mix | YODAS and related | models Apache-2.0; YODAS card CC-BY-3.0 | Used by the shipped TinyASR packs |

## Roadmap table

Expected WER is the best published figure we could verify, not a Sloth measurement unless marked. Effort is relative engineering work, not a calendar estimate.

| Language | Best on-device candidate | Size | Expected WER | Licence | Effort |
|---|---|---|---|---|---|
| Assamese | TinyASR `gu-bn-pa-si-or-as` after Zapformer lands; else Shruti Assamese | 36.5 MiB gz / 29.7 MB | TinyASR FLEURS 19.5; IndicConformer IndicVoices valid 16.6 | Apache-2.0 / MIT | Medium: Zapformer backend |
| Bengali | TinyASR `bn.tzf` | 34.2 MiB gz | TinyASR FLEURS 14.4; this VM upstream sample 3.4% on 6 clips | Apache-2.0 | Medium: Zapformer backend |
| Bodo | IndicConformer Bodo for accuracy; Shruti Bodo for size | ~138 MB int8 / 29.7 MB | IndicConformer IndicVoices valid 22.4; Shruti 34.5 | MIT / Apache-2.0 | High: new backend or Zapformer fine-tune on IndicVoices |
| Dogri | IndicConformer Dogri; Shruti Dogri | ~138 MB / 29.7 MB | IndicConformer 30.6; Shruti 43.5 | MIT / Apache-2.0 | High |
| Gujarati | TinyASR `gu-bn-pa-si-or-as` | 36.5 MiB gz | TinyASR FLEURS 17.6 | Apache-2.0 | Medium: Zapformer |
| Hindi | TinyASR `hi-mr-ur` | 30.4 MiB gz | TinyASR FLEURS 10.4; upstream sample 8.8% | Apache-2.0 | Low for the pack; C decoder still lags upstream |
| Kannada | TinyASR `ta-te-kn-ml` | 37.0 MiB gz | TinyASR FLEURS 19.0 | Apache-2.0 | Medium: Zapformer |
| Kashmiri | IndicConformer Kashmiri; Shruti Kashmiri | ~138 MB / 29.7 MB | IndicConformer 33.0; Shruti 43.0 | MIT / Apache-2.0 | High |
| Konkani | IndicConformer Konkani; Shruti Konkani | ~138 MB / 29.7 MB | IndicConformer 26.4; Shruti 41.4 | MIT / Apache-2.0 | High |
| Maithili | IndicConformer Maithili; Shruti Maithili | ~138 MB / 29.7 MB | IndicConformer 29.7; Shruti 42.5 | MIT / Apache-2.0 | High |
| Malayalam | TinyASR `ta-te-kn-ml` | 37.0 MiB gz | TinyASR FLEURS 18.7 | Apache-2.0 | Medium: Zapformer |
| Manipuri | IndicConformer Manipuri; Shruti Manipuri | ~138 MB / 29.7 MB | IndicConformer 18.7; Shruti 36.0 | MIT / Apache-2.0 | High |
| Marathi | TinyASR `hi-mr-ur` | 30.4 MiB gz | TinyASR FLEURS 18.2; upstream sample 14.5% | Apache-2.0 | Low for the pack |
| Nepali | IndicConformer Nepali for accuracy; Shruti Nepali or Ratna for size | ~138 MB / 29.7 MB / 35 MB | IndicConformer FLEURS 29.9; Shruti FLEURS 46.0; Ratna FLEURS 55.9 | MIT / Apache-2.0 | High: no TinyASR Nepali pack |
| Odia | TinyASR `gu-bn-pa-si-or-as` | 36.5 MiB gz | TinyASR FLEURS 19.7 | Apache-2.0 | Medium: Zapformer |
| Punjabi | TinyASR `gu-bn-pa-si-or-as` | 36.5 MiB gz | TinyASR FLEURS 16.6 | Apache-2.0 | Medium: Zapformer |
| Sanskrit | IndicConformer Sanskrit; Shruti Sanskrit; Kathbath exists | ~138 MB / 29.7 MB | IndicConformer IndicVoices valid 19.6–24.4; Shruti 30.9 | MIT / Apache-2.0 | High |
| Santali | IndicConformer Santali; Shruti Santali | ~138 MB / 29.7 MB | IndicConformer 28.8; Shruti 40.3 | MIT / Apache-2.0 | High |
| Sindhi | IndicConformer Sindhi; Shruti Sindhi | ~138 MB / 29.7 MB | IndicConformer 22.3; Shruti 33.0 | MIT / Apache-2.0 | High |
| Tamil | TinyASR `ta-te-kn-ml` | 37.0 MiB gz | TinyASR FLEURS 25.0; upstream sample 4.8% on 4 clips | Apache-2.0 | Medium: Zapformer |
| Telugu | TinyASR `ta-te-kn-ml` | 37.0 MiB gz | TinyASR FLEURS 21.2 | Apache-2.0 | Medium: Zapformer |
| Urdu | TinyASR `hi-mr-ur` | 30.4 MiB gz | TinyASR FLEURS 13.1 | Apache-2.0 | Low for the pack |

Near-perfect accuracy is not available from any verified on-device model in this table. Hindi is the closest TinyASR language. Several missing languages sit above 25–40% WER even on the larger IndicConformer models.

## What this VM could not do

- Fine-tune or QAT a TinyASR checkpoint (needs CUDA, icefall, k2).
- Convert IndicConformer or Shruti weights into `.tzf`.
- Run full FLEURS or IndicVoices test sets.
- Ship a C tinylid inference engine; this PR only probes the TLID header. Inference numbers above used upstream TinyASR's `tinylid`.
