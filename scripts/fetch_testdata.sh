#!/usr/bin/env bash
# Download the reference TinyASR model and JFK clip into a cache directory.
# Exit 0 with TV_TESTDATA_OK=0 when the network or host is unavailable.
set -euo pipefail

CACHE_DIR="${TINYVOICE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/tinyvoice}"
MODEL_GZ_URL="https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-es-it-pt.tzf.gz"
CLIP_URL="https://github.com/ggerganov/whisper.cpp/raw/master/samples/jfk.wav"
MODEL_GZ_SHA256="7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20"
MODEL_SHA256="93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3"
CLIP_SHA256="59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"

mkdir -p "$CACHE_DIR"
MODEL_GZ="$CACHE_DIR/en-es-it-pt.tzf.gz"
MODEL="$CACHE_DIR/en-es-it-pt.tzf"
CLIP="$CACHE_DIR/jfk.wav"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

fetch() {
  local url="$1" dest="$2" expect="$3"
  if [[ -f "$dest" ]] && [[ "$(sha256_of "$dest")" == "$expect" ]]; then
    return 0
  fi
  local tmp
  tmp="$(mktemp "$CACHE_DIR/download.XXXXXX")"
  if ! curl -fsSL --retry 3 --retry-delay 2 -o "$tmp" "$url"; then
    rm -f "$tmp"
    return 1
  fi
  if [[ "$(sha256_of "$tmp")" != "$expect" ]]; then
    echo "checksum mismatch for $url" >&2
    rm -f "$tmp"
    return 1
  fi
  mv "$tmp" "$dest"
}

export TV_TESTDATA_OK=0
export TV_MODEL_PATH="$MODEL"
export TV_CLIP_PATH="$CLIP"

if ! fetch "$MODEL_GZ_URL" "$MODEL_GZ" "$MODEL_GZ_SHA256"; then
  echo "skip: could not download TinyASR model"
  exit 0
fi
if [[ ! -f "$MODEL" ]] || [[ "$(sha256_of "$MODEL")" != "$MODEL_SHA256" ]]; then
  gzip -dc "$MODEL_GZ" > "$MODEL.tmp"
  if [[ "$(sha256_of "$MODEL.tmp")" != "$MODEL_SHA256" ]]; then
    echo "checksum mismatch for decompressed model" >&2
    rm -f "$MODEL.tmp"
    exit 1
  fi
  mv "$MODEL.tmp" "$MODEL"
fi
if ! fetch "$CLIP_URL" "$CLIP" "$CLIP_SHA256"; then
  echo "skip: could not download reference clip"
  exit 0
fi

TV_TESTDATA_OK=1
echo "testdata ready: $MODEL $CLIP"
