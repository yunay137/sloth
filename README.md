# tinyvoice

Ultra-fast, super-lightweight, zero-dependency **C11** on-device speech-to-text inference engine for smartphones, running **Telegram's TinyASR** INT4 Zipformer2 models (`.tzf`, TZF1–TZF7) directly in packed 4-bit memory for real-time voice typing.

Drop-in compatible with the `tinyasr.h` (API v10) C ABI.

## Highlights

- **Tiny binary**: `libtinyvoice.so` ~135 KB, CLI ~136 KB (zero external runtime dependencies beyond `libm` and `pthread`).
- **Low memory**: ~46 MB peak RSS in live streaming mode (36 MB INT4 model stays packed as 4-bit nibbles directly in RAM — zero float unpacking!).
- **Fast CPU inference**:
  - **ARM64 NEON / `dotprod`**: hand-tuned INT4×INT8 grouped-64 (`vdotq_s32`) matmul & NEON `swoosh` activations for smartphones.
  - **x86_64 AVX2 / FMA**: overflow-free `_mm256_maddubs_epi16` INT4×INT8 grouped-64 matmul with 4-row weight reuse, AVX2 minimax `exp`/`softplus`/`swoosh`, adaptive spin-wait pthread pool.
  - **Portable C11 scalar** fallback for any platform including WebAssembly.
- **Full-context + live streaming**: real-time incremental `partial` updates and final `commit` events with word timestamps, punctuation, and sentence capitalization.
- **Mobile ready**: includes Android NDK (`CMakeLists.txt`, `tv_jni.c`, `TinyVoiceBridge.kt`) and iOS (`build_ios.sh`, `TinyVoice.swift`) voice-to-type bridges.

## Measured Benchmarks (x86_64, `en-es-it-pt.tzf` 36 MB INT4, 11.00s real speech `jfk.wav`)

| Mode | Threads | Beam | Load | Infer | RTFx | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Streaming | 1 | — | 25.0 ms | 397.1 ms | **27.7×** | **46.1 MB** |
| Streaming | 4 | — | 26.0 ms | 200.9 ms | **54.8×** | **46.7 MB** |
| Full-context | 1 | 4 | 24.9 ms | 398.3 ms | **27.6×** | **55.3 MB** |
| Full-context | 2 | 4 | 23.0 ms | 269.5 ms | **40.8×** | **55.4 MB** |
| Full-context | 4 | 4 | 27.3 ms | 187.3 ms | **58.7×** | **55.8 MB** |
| Full-context | 4 | 1 | 24.5 ms | 166.3 ms | **66.1×** | **55.5 MB** |

Output on `jfk.wav` (`beam=4`):
> And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.

## Quick Start

### 1. Build & test

```bash
make -j
make test
```

### 2. Get a Telegram TinyASR model

Download any Zipformer2 `.tzf.gz` pack from [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) (Apache 2.0) and decompress it:

```bash
hf download TelegramMessenger/TinyASR models/en-es-it-pt.tzf.gz --local-dir ./models
gzip -d ./models/models/en-es-it-pt.tzf.gz
```

### 3. Transcribe / dictate

```bash
# Full-context (highest accuracy, beam=4)
./tinyvoice --model ./models/models/en-es-it-pt.tzf --lang en --audio speech.wav --beam 4 --threads 4 --bench

# Real-time streaming mode (lowest RAM, live partials)
./tinyvoice --model ./models/models/en-es-it-pt.tzf --lang en --audio speech.wav --threads 2 --stream --json
```

## Smartphone Integration

### Android (ARM64 `dotprod` + JNI + `AudioRecord`)
```bash
export ANDROID_NDK_HOME=/path/to/android-ndk
./mobile/android/build_android.sh
```
Drop `mobile/android/TinyVoiceBridge.kt` into your app or `InputMethodService` to stream mic audio directly into text input. Use `bigCores = 2` (or prime-core count) for best phone latency/battery.

### iOS (ARM64 `dotprod` + Swift + `AVAudioEngine`)
```bash
./mobile/ios/build_ios.sh
```
Add `include/tinyasr.h` to your bridging header, link `libtinyvoice.a`, and use `mobile/ios/TinyVoice.swift`.

## Layout

- `include/tinyasr.h` — Public C11 API (compatible with `tinyasr` v10 ABI)
- `src/tv_kernels.c` — SIMD INT4/INT8 quantized matmul & vectorized activations
- `src/tv_pool.c` — Adaptive spin-wait pthread barrier pool (+ GCD/custom callback hook)
- `src/tv_fbank.c` — Kaldi-compatible 80-bin log-mel filterbank (streaming + batch)
- `src/tv_vad.c` — Lightweight streaming adaptive VAD (< 2 KB RAM)
- `src/tv_tzf.c` — Streaming `.tzf` (TZF1–TZF7) parser
- `src/tv_zipformer.c` — Zipformer2 encoder (full-context + chunk streaming + EOU head)
- `src/tv_decoder.c` — Stateless RNN-T greedy & modified beam search + word formatting/JSON
- `src/tv_api.c` — `tinyasr_*` session & file API
- `cli/tinyvoice_cli.c` — Minimal WAV CLI transcriber & benchmark runner
- `tests/test_kernels.c` — Kernel accuracy, microbenchmark, fbank, VAD, and API tests
- `mobile/android/`, `mobile/ios/` — Smartphone build scripts and voice-to-type bridges

## License

Apache-2.0 (matching `TelegramMessenger/TinyASR`).
