# Sloth / tinyvoice

On-device voice dictation. The C11 engine lives in `src/`. The Android app lives in `mobile/android/`. v1 is a floating accessibility bubble, not an IME.

## Product rules

- Audio and text stay on the phone. Downloading public model packs is allowed.
- minSdk 26. Ship `arm64-v8a` and `x86_64` only.
- Accuracy first, then size, speed, ease of use, battery, then visuals.
- No placeholders, stubs, or unfinished features in a release build.
- Third-party code must be Apache, MIT, or BSD. Credit every source in `NOTICE`.

## Build and test

```bash
make -j
make test
make fuzz
make budget
```

Android (from `mobile/android/`):

```bash
./gradlew testDebugUnitTest assembleRelease
```

## Engine notes

- Load `.tzf` through the checked parser. Reject overflowing tensors.
- Grow buffers with `tv_realloc` or `tv_xrealloc`. Do not call `realloc` directly in `src/`.
- Keep `tv_vocab_rewrite_words` as a longest-span lookup. Multi-word contacts such as "Priya Sharma" must keep every word.
- Streaming commit may skip the second full pass on low-CPU sessions and reuse the streaming encoder result.

## Android notes

- JNI handles are mutex-protected. Free a session before the model, or let the last session free a closed model.
- Official packs are verified with SHA-256 at download time and installed by atomic rename.
- The bubble is an accessibility overlay. Do not add an IME in this release.
