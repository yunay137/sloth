#!/usr/bin/env bash
set -euo pipefail

# Installs the Android SDK, platform-tools (adb), NDK, CMake, and optional emulator
# system image required to build and run instrumented tests for tinyvoice.
#
# Usage:
#   ./mobile/android/setup_android_kit.sh [--with-emulator]
#
# Environment overrides:
#   ANDROID_HOME      (default: $HOME/Android/Sdk)
#   ANDROID_API_LEVEL (default: 35)
#   ANDROID_BUILD_TOOLS (default: 35.0.0)
#   ANDROID_NDK_VER   (default: 27.2.12479018)
#   ANDROID_CMAKE_VER (default: 3.22.1)

WITH_EMULATOR=0
if [[ "${1:-}" == "--with-emulator" ]]; then
  WITH_EMULATOR=1
fi

ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/Sdk}"
API_LEVEL="${ANDROID_API_LEVEL:-35}"
BUILD_TOOLS="${ANDROID_BUILD_TOOLS:-35.0.0}"
NDK_VER="${ANDROID_NDK_VER:-27.2.12479018}"
CMAKE_VER="${ANDROID_CMAKE_VER:-3.22.1}"
CMDLINE_ZIP="commandlinetools-linux-11076708_latest.zip"
CMDLINE_URL="https://dl.google.com/android/repository/${CMDLINE_ZIP}"

mkdir -p "${ANDROID_HOME}/cmdline-tools"

if [[ ! -x "${ANDROID_HOME}/cmdline-tools/latest/bin/sdkmanager" ]]; then
  echo "[1/4] Downloading Android command-line tools..."
  TMP_ZIP="$(mktemp /tmp/cmdline-tools-XXXX.zip)"
  trap 'rm -f "$TMP_ZIP"' EXIT
  curl -fL "$CMDLINE_URL" -o "$TMP_ZIP"
  rm -rf "${ANDROID_HOME}/cmdline-tools/latest" "${ANDROID_HOME}/cmdline-tools/cmdline-tools"
  unzip -q "$TMP_ZIP" -d "${ANDROID_HOME}/cmdline-tools"
  mv "${ANDROID_HOME}/cmdline-tools/cmdline-tools" "${ANDROID_HOME}/cmdline-tools/latest"
fi

SDKMANAGER="${ANDROID_HOME}/cmdline-tools/latest/bin/sdkmanager"
export ANDROID_HOME
export ANDROID_SDK_ROOT="${ANDROID_HOME}"
export PATH="${ANDROID_HOME}/cmdline-tools/latest/bin:${ANDROID_HOME}/platform-tools:${ANDROID_HOME}/emulator:${PATH}"

echo "[2/4] Accepting Android SDK licenses..."
yes | "$SDKMANAGER" --licenses >/dev/null || true

PACKAGES=(
  "platform-tools"
  "platforms;android-${API_LEVEL}"
  "build-tools;${BUILD_TOOLS}"
  "ndk;${NDK_VER}"
  "cmake;${CMAKE_VER}"
)

if [[ "$WITH_EMULATOR" -eq 1 ]]; then
  PACKAGES+=(
    "emulator"
    "system-images;android-${API_LEVEL};google_apis;x86_64"
  )
fi

echo "[3/4] Installing Android testing kit packages: ${PACKAGES[*]}"
"$SDKMANAGER" "${PACKAGES[@]}"

echo "[4/4] Installed successfully!"
cat <<EOF

Add to your shell profile (~/.bashrc / ~/.zshrc):
  export ANDROID_HOME="${ANDROID_HOME}"
  export ANDROID_NDK_HOME="${ANDROID_HOME}/ndk/${NDK_VER}"
  export PATH="\$ANDROID_HOME/cmdline-tools/latest/bin:\$ANDROID_HOME/platform-tools:\$ANDROID_HOME/emulator:\$PATH"

Next steps:
  ./mobile/android/build_android.sh
  ./mobile/android/run_android_tests.sh
EOF
