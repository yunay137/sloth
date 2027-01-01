# Measured results

FLEURS test split, NFC normalisation, punctuation stripped before scoring. Beam 4, 1 thread. Clip counts are the full test split for the languages below. 95% bootstrap intervals are over utterances.

The original engine on `main` cannot load the Zapformer packs (`bn`, `ta-te-kn-ml`, `gu-bn-pa-si-or-as`). Those languages have no baseline WER. Full-split after numbers for Assamese, Bengali, Gujarati, Kannada, Malayalam, Odia, Punjabi, Tamil, and Telugu were still running when this file was written.

## Hindi, Marathi, Urdu, English

| Lang | Mode | Clips | Before WER | After WER | After 95% CI | Before CER | After CER | After RTFx | After RSS |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| hi | stream | 418 | 235.5% | 10.7% | 9.9–11.7% | 121.0% | 4.0% | 2.9x | 88.6 MB |
| hi | full | 418 | 93.2% | 10.5% | 9.8–11.5% | 41.7% | 3.8% | 3.2x | 86.0 MB |
| mr | stream | 1015 | 267.3% | 20.0% | 19.1–20.9% | 109.2% | 6.5% | 2.9x | 89.3 MB |
| mr | full | 1015 | 116.2% | 19.6% | 18.8–20.5% | 39.6% | 5.9% | 3.2x | 87.4 MB |
| ur | stream | 299 | 203.2% | 16.1% | 14.9–17.2% | 117.6% | 5.6% | 3.0x | 87.9 MB |
| ur | full | 299 | 75.4% | 16.1% | 14.9–17.2% | 36.4% | 5.6% | 3.3x | 85.4 MB |
| en | stream | 647 | 68.1% | 11.8% | 10.9–12.6% | 64.0% | 4.8% | 11.3x | 86.2 MB |
| en | full | 647 | 11.8% | 11.7% | 10.9–12.6% | 4.9% | 4.8% | 25.7x | 79.5 MB |

Before, the Hindi/Marathi/Urdu packs decoded with repeated tokens because the engine ignored the TDT duration head and the LSTM decoder. Streaming also ignored beam search. After, streaming finish runs a full-context second pass, so stream and full WER are close. The cost is latency: Hindi stream RTFx fell from 31.6x to 2.9x on this x86 host. English full RTFx stayed near the baseline (26.6x to 25.7x).

A silence gate that treated peak below 0.004 as silence dropped quiet English FLEURS clips and raised English full WER to 19.0%. The gate now drops only peak below 0.0002. The table above is after that fix.

ARM phone latency was not measured on a device. These RTFx numbers are from this x86_64 AVX2 host.

## Punctuation

`bench/punct_f1.py` strips punctuation from FLEURS references and scores bag-of-marks restoration. It does not score ASR hypotheses. n=40 per language.

| Lang | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| en | 1.000 | 0.408 | 0.580 |
| hi | 0.250 | 0.147 | 0.185 |
| bn | 0.150 | 0.056 | 0.082 |
| ta | 0.950 | 0.400 | 0.563 |
| ur | 0.900 | 0.439 | 0.590 |

Hindi and Bengali F1 are low. Engine tests check that punctuation does not change the recognised words.

## Apps and tech biasing

Synthetic eSpeak NG clips, 15 prompts, 30 entity mentions. Generator licence GPL-3.0. Clips are not committed.

- Entity hits: 5/30 without the pack, 8/30 with `vocab/apps-tech-v1.tvocab`
- False triggers on 3 unrelated prompts: 0 before, 0 after
- One Hindi unrelated prompt changed from `I was back here.` to `I most apart artist.` with the pack on. The entity false-trigger count stayed 0, and the transcript still changed.

An n-gram language model was not added. No measurement showed a gain, and a general Indic ARPA model would add megabytes the hotword pack does not need.

## Names

Synthetic eSpeak NG clips, 24 name mentions. See `bench/names-results.json`.

- Name recall: 0/24 with no pack, 3/24 with `vocab/names-v1.tvocab` at boost 0.40, 3/24 with the pack plus the contact `Priya Sharma`
- False triggers on 3 unrelated prompts: 0
- 40-clip FLEURS WER, beam 1: English 13.74% to 13.51%, Hindi 8.65% to 8.44%
- Boost 1.45 raised Hindi WER on a 20-clip check from 6.36% to 8.26%, so the pack default is 0.40

Contact boosting did not recover `Priya` on the synthetic clip. The decoder never got close enough for the boost to select that name. Gurpreet is absent from the Wikidata names extract and from the Census files used here, and Wikidata has no given-name item with that English label, so the pack does not contain it.

Pack size: 357 KB. Graph build for Hindi with the names pack and the apps pack: 18 ms on this host.
