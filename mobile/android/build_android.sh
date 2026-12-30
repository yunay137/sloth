#!/usr/bin/env bash
set -euo pipefail
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to your Android NDK path}"
OUT_DIR="$(cd "$(dirname "$0")" && pwd)/build_arm64"
cmake -S "$(dirname "$0")" -B "$OUT_DIR" \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-24 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$OUT_DIR" -j
ls -lh "$OUT_DIR/libtinyvoice.so"
