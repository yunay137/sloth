# Sloth accuracy benchmark

Reproducible per-language WER/CER for the `tinyvoice` engine.

## Data

Primary set: [FLEURS](https://huggingface.co/datasets/google/fleurs) test split (CC-BY-4.0).

```bash
python3 bench/download_eval.py --root /tmp/sloth-eval
```

Kathbath and IndicVoices are gated on Hugging Face. If you already have a local copy, point `--data` at a FLEURS-style tree or extend `run_wer.py`.

Models are **not** committed. Download the TinyASR packs:

```bash
mkdir -p models
for f in hi-mr-ur bn ta-te-kn-ml gu-bn-pa-si-or-as en-es-it-pt; do
  curl -L -o models/$f.tzf.gz https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/$f.tzf.gz
  gzip -dk models/$f.tzf.gz
done
```

## Run

```bash
pip install jiwer
make
python3 bench/run_wer.py --mode ci          # 4 clips / language, stream + full
python3 bench/run_wer.py --mode nightly     # 40 clips / language
python3 bench/run_wer.py --mode full        # entire FLEURS test split
python3 bench/punct_f1.py --limit 40
```

Text is NFC-normalised, case-folded, and stripped of punctuation (including danda) before scoring. Hindi/Marathi decode with `hi-Deva` / `mr-Deva`.
