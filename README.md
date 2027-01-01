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

# Import a checksummed language pack (see docs/LANGPACK.md)
python3 tools/make_langpack.py --src ./models/models/hi-mr-ur.tzf --out ./packs/hi-mr-ur
./tinyvoice --validate-pack ./packs/hi-mr-ur
./tinyvoice --list-packs ./packs
./tinyvoice --pack ./packs/hi-mr-ur --lang hi --audio speech.wav --beam 4
```

Hindi/Marathi also expose dual-script codes: `hi` / `mr` may keep English words in Latin; `hi-Deva` / `mr-Deva` force Devanagari. Spoken language ID uses TinyASR `tinylid` (~4 MB); this tree currently probes that file and documents coverage in `docs/INDIC_ROADMAP.md`.

```bash
# Real-time streaming mode (lowest RAM, live partials)
./tinyvoice --model ./models/models/en-es-it-pt.tzf --lang en --audio speech.wav --threads 2 --stream --json
```

## Smartphone Integration

### Android dictation app

The host app lives in `mobile/android/`. It is **not** an IME. A floating sloth bubble appears above the system keyboard when an editable field is focused.

#### Build the APK

Required toolchain:

- JDK 17
- Android SDK Platform 35 and Build-Tools 35.0.0
- Android NDK `26.3.11579264`
- CMake 3.22.1
- Gradle 8.9 (via the wrapper)

```bash
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/Sdk}"
export ANDROID_SDK_ROOT="$ANDROID_HOME"
# Optional first-time SDK install (writes nothing into the repo):
#   ./mobile/android/setup_android_kit.sh
# Then create mobile/android/local.properties with:
#   sdk.dir=/absolute/path/to/Android/Sdk

cd mobile/android
./gradlew testDebugUnitTest assembleRelease
```

The release APK is written to `mobile/android/app/build/outputs/apk/release/app-release-unsigned.apk` unless a signing config is added. Install a debug build with:

```bash
cd mobile/android && ./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

**minSdk 26** covers notification channels and `TYPE_ACCESSIBILITY_OVERLAY` (API 22+) while still reaching older low-end phones. The APK ships `arm64-v8a` and `x86_64`. Models are imported or downloaded, not bundled.

#### Fetch model packs

The app can download the official English and Hindi packs on first run. To fetch them yourself:

```bash
mkdir -p models
curl -L -o models/en-es-it-pt.tzf.gz \
  https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-es-it-pt.tzf.gz
curl -L -o models/hi-mr-ur.tzf.gz \
  https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/hi-mr-ur.tzf.gz
gzip -dk models/en-es-it-pt.tzf.gz models/hi-mr-ur.tzf.gz
```

Then import the `.tzf` or `.tzf.gz` file from the Sloth home screen. Other Indic packs on the same Hugging Face repo include `bn.tzf.gz`, `gu-bn-pa-si-or-as.tzf.gz`, and `ta-te-kn-ml.tzf.gz`.

#### Setup
1. Open Sloth and allow the microphone.
2. Tap **Turn on the bubble** and enable the Sloth accessibility service.
3. Tap **Download English** or **Download Hindi**. The app fetches the official Apache-2.0 TinyASR pack, unpacks it, and validates it.
4. Or import a `.tzf` / `.tzf.gz` file yourself.
5. Pick the session language.

#### Permissions
- `RECORD_AUDIO` for dictation
- Accessibility service for focus, keyboard visibility, overlay, and text insertion
- Foreground microphone service while a session is running
- No `SYSTEM_ALERT_WINDOW`: the bubble uses `TYPE_ACCESSIBILITY_OVERLAY`

#### How to test
- **Host box:** tap Dictate, speak, tap Stop. Partial text should replace in place.
- **Bubble:** open any app, focus a text field so the keyboard is up. Tap the bubble to dictate into that field. Drag to move. Hold to hide. Re-enable from settings.
- **Creature:** while dictating, a builder sprite sits near the cursor and follows the sprite manifest in `assets/sprites/creature.json`.
- **Widget:** add the Sloth widget, tap Dictate, Stop. Text is handed to notes (see below).
- **Packs:** download English or Hindi, import a file, tap the pack list to cycle selection, remove a pack.

Official download URLs:
- English: `https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-es-it-pt.tzf.gz` (also speaks Spanish, Italian, Portuguese)
- Hindi: `https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/hi-mr-ur.tzf.gz` (also speaks Marathi and Urdu)
- Other Indic packs on the same repo: `bn.tzf.gz`, `gu-bn-pa-si-or-as.tzf.gz`, `ta-te-kn-ml.tzf.gz`

#### Insertion and limits
Text is written with `ACTION_SET_TEXT`, falling back to paste. Existing text and cursor position are preserved. Password fields are skipped. Some apps block accessibility or ignore `SET_TEXT`. Keyboard detection uses accessibility window type `TYPE_INPUT_METHOD`. WebViews and custom editors may not expose a cursor, so the creature falls back to field bounds.

Live partials replace the previous partial span. Committed text is appended once. Final transcripts go through the engine punctuator.

#### Notes handoff
Android has no universal notes app. On API 34+ the widget tries `ACTION_CREATE_NOTE`. Otherwise it shares to a notes package chosen once in the host app, or opens the share sheet.

#### Play policy
The accessibility service is used only to find the focused field, place the bubble, and insert dictated text. It is not an accessibility tool for disabled users by default, which is a Play review risk and must be declared accurately.

### Android engine bridge (ARM64 `dotprod` + JNI + `AudioRecord`)
```bash
export ANDROID_NDK_HOME=/path/to/android-ndk
./mobile/android/build_android.sh
```

### iOS (ARM64 `dotprod` + Swift + `AVAudioEngine`)
```bash
./mobile/ios/build_ios.sh
```
Add `include/tinyasr.h` to your bridging header, link `libtinyvoice.a`, and use `mobile/ios/TinyVoice.swift`.

## A/B Comparison: C11 vs Pure Blood (`blood 0.0.25`)

Full pure-Blood implementation lives in `blood_tinyvoice/` (zero C FFI, zero GC, `std.simd.u8x32.usdot` + `std.simd.f32x8.fma` + `std.tasks.PoolTasks`). Interleaved A/B benchmark (5 pairs + warmup, `en-es-it-pt.tzf` 36 MB INT4, `jfk.wav` 11.00 s, `x86_64` AVX2):

| Config | Engine | Load | Infer (med) | RTFx | Wall | Peak RSS | B/C | Output |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1T `beam=4` | C11 | 24.6 ms | 310.6 ms | **35.4×** | 336.1 ms | **55.4 MB** | 1.00× | exact |
| 1T `beam=4` | Blood | 41.6 ms | 1196.4 ms | **9.2×** | 1243.6 ms | **78.1 MB** | 3.85× | exact |
| 2T `beam=4` | C11 | 23.8 ms | 211.3 ms | **52.1×** | 239.1 ms | **55.5 MB** | 1.00× | exact |
| 2T `beam=4` | Blood | 40.3 ms | 886.1 ms | **12.4×** | 930.4 ms | **78.0 MB** | 4.19× | exact |
| 4T `beam=4` | C11 | 23.7 ms | 161.0 ms | **68.3×** | 189.2 ms | **55.9 MB** | 1.00× | exact |
| 4T `beam=4` | Blood | 43.2 ms | 661.5 ms | **16.6×** | 711.2 ms | **78.0 MB** | 4.11× | exact |
| 4T `beam=1` | C11 | 24.0 ms | 139.2 ms | **79.0×** | 170.2 ms | **56.0 MB** | 1.00× | exact |
| 4T `beam=1` | Blood | 40.6 ms | 539.4 ms | **20.4×** | 597.3 ms | **78.0 MB** | 3.87× | exact |

Binary sizes: **C11 = 139.8 KB** vs **Blood = 695.1 KB**.

## Instant Voice-to-Type Upgrades (Qwen4 / DFlash2 / MFlashKV-Inspired)

Both engines now implement:
- **DFlash2-style speculative live typing (`--instant 80`)**: emits instant live preview words every 80 ms inside `tail` from a read-only snapshot of the committed state, then verifies & locks them into `open` on each 320 ms chunk.
- **Fixed-size ring state cache & zero-alloc bump arena** (C11 `tv_arena`): eliminates per-layer heap churn inside streaming chunks.
- **VAD silence short-circuiting**: skips Zipformer2 encoder layers during sustained silence to cut phone battery draw & thermals.

Measured on `jfk.wav` (11.00 s, `en-es-it-pt.tzf`, 4 threads):

| Mode | Engine | Load | Infer | RTFx | TTFW | Hop p50 | Hop p95 | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full `beam=4` | C11 | 19.9 ms | 127.2 ms | **86.5×** | — | — | — | **55.9 MB** |
| Stream (320 ms) | C11 | 24.6 ms | 135.4 ms | **81.3×** | 1503.9 ms | 0.02 ms | 3.81 ms | **46.8 MB** |
| Instant (80 ms) | C11 | 18.1 ms | 500.3 ms | **22.0×** | **1203.8 ms** (-300 ms) | **3.69 ms** | **3.77 ms** | **47.5 MB** |
| Stream (320 ms) | Blood | 39.1 ms | 729.6 ms | **15.1×** | 1520.5 ms | 0.00 ms | 22.00 ms | **78.2 MB** |
| Instant (80 ms) | Blood | 39.7 ms | 2887.0 ms | **3.8×** | **1220.4 ms** (-300 ms) | **20.32 ms** | **22.43 ms** | **78.2 MB** |

*(Note: `jfk.wav` begins speaking at ~1.0 s, so `1203.8 ms` TTFW is **~200 ms** from speech onset to first word appearing on screen, updating every 80 ms with **< 4 ms** compute in C11.)*

## Layout

- `include/tinyasr.h` — Public C11 API (compatible with `tinyasr` v10 ABI)
- `src/tv_kernels.c` — SIMD INT4/INT8 quantized matmul & vectorized activations
- `src/tv_pool.c` — Adaptive spin-wait pthread barrier pool (+ GCD/custom callback hook)
- `src/tv_fbank.c` — Kaldi-compatible 80-bin log-mel filterbank (streaming + batch)
- `src/tv_vad.c` — Lightweight streaming adaptive VAD (< 2 KB RAM)
- `src/tv_tzf.c` — Streaming `.tzf` (TZF1–TZF7) parser
- `src/tv_pack.c` — `sloth-langpack` v1 list / validate / load
- `src/tv_lid.c` — `tinylid` TLID header probe
- `docs/LANGPACK.md`, `docs/INDIC_ROADMAP.md` — pack format and 22-language plan
- `src/tv_zipformer.c` — Zipformer2 encoder (full-context + chunk streaming + EOU head)
- `src/tv_decoder.c` — Stateless RNN-T greedy & modified beam search + word formatting/JSON
- `src/tv_api.c` — `tinyasr_*` session & file API
- `cli/tinyvoice_cli.c` — Minimal WAV CLI transcriber & benchmark runner
- `tests/test_kernels.c` — Kernel accuracy, microbenchmark, fbank, VAD, and API tests
- `mobile/android/`, `mobile/ios/` — Smartphone build scripts and voice-to-type bridges

## Visual identity

Character art, sprite sheets, launcher icons, onboarding illustrations, and Material 3 tokens live in [`design/`](design/README.md). Android-ready copies are in `mobile/android/sloth-res/`. Rebuild with `python3 design/generate_assets.py`.

## License

Apache-2.0 (matching `TelegramMessenger/TinyASR`).
