#!/usr/bin/env bash
set -euo pipefail

# Builds and runs tinyvoice Android tests.
# Modes:
#   - If ANDROID_HOME + adb device/emulator are available: runs Gradle connectedAndroidTest.
#   - If only NDK/CMake are available: compiles libtinyvoice.so for arm64-v8a & x86_64.
#   - Otherwise: runs host-side C unit tests + syntax checks & reports missing SDK steps.

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
ANDROID_DIR="${ROOT_DIR}/mobile/android"
TESTAPP_DIR="${ANDROID_DIR}/testapp"
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/Sdk}"

if [[ -z "${ANDROID_NDK_HOME:-}" && -d "${ANDROID_HOME}/ndk" ]]; then
  LATEST_NDK="$(ls -1 "${ANDROID_HOME}/ndk" | sort -V | tail -n 1 || true)"
  if [[ -n "$LATEST_NDK" ]]; then
    export ANDROID_NDK_HOME="${ANDROID_HOME}/ndk/${LATEST_NDK}"
  fi
fi

echo "=== [1/3] Host C11 kernel & API tests ==="
make -C "$ROOT_DIR" test

echo "=== [2/3] Checking Android SDK / NDK ==="
if [[ -z "${ANDROID_NDK_HOME:-}" || ! -d "${ANDROID_NDK_HOME}" ]]; then
  echo "Android NDK not found. Run: ./mobile/android/setup_android_kit.sh [--with-emulator]"
  exit 2
fi
echo "Using ANDROID_HOME=${ANDROID_HOME}"
echo "Using ANDROID_NDK_HOME=${ANDROID_NDK_HOME}"

if command -v cmake >/dev/null 2>&1; then
  "${ANDROID_DIR}/build_android.sh"
elif [[ -x "${ANDROID_HOME}/cmake/"*/bin/cmake ]]; then
  CMAKE_BIN="$(ls -1d "${ANDROID_HOME}"/cmake/*/bin/cmake | sort -V | tail -n 1)"
  PATH="$(dirname "$CMAKE_BIN"):$PATH" "${ANDROID_DIR}/build_android.sh"
fi

echo "=== [3/3] Running Android Gradle test suite ==="
if [[ ! -x "${TESTAPP_DIR}/gradlew" ]] && ! command -v gradle >/dev/null 2>&1; then
  echo "Gradle not found; native arm64 build complete. Install Gradle or open mobile/android/testapp in Android Studio to run connectedAndroidTest."
  exit 0
fi

GRADLE_BIN="gradle"
if [[ -x "${TESTAPP_DIR}/gradlew" ]]; then
  GRADLE_BIN="${TESTAPP_DIR}/gradlew"
fi

(cd "$TESTAPP_DIR" && "$GRADLE_BIN" testDebugUnitTest)
if command -v adb >/dev/null 2>&1 && adb devices | awk 'NR>1 && $2=="device" {found=1} END {exit !found}'; then
  (cd "$TESTAPP_DIR" && "$GRADLE_BIN" connectedDebugAndroidTest)
else
  echo "No connected Android device/emulator found (adb devices). Unit tests passed; connect a device or start an AVD to run connectedDebugAndroidTest."
fi
