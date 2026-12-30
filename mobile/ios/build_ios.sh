#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/mobile/ios/build"
mkdir -p "$OUT"
SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
CFLAGS="-O3 -std=c11 -arch arm64 -isysroot $SDK -miphoneos-version-min=14.0 -march=armv8.2-a+dotprod+fp16 -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -I$ROOT/include -I$ROOT/src"
SRCS=("$ROOT"/src/tv_*.c)
OBJS=()
for s in "${SRCS[@]}"; do
    o="$OUT/$(basename "${s%.c}.o")"
    xcrun clang $CFLAGS -c "$s" -o "$o"
    OBJS+=("$o")
done
xcrun ar rcs "$OUT/libtinyvoice.a" "${OBJS[@]}"
ls -lh "$OUT/libtinyvoice.a"
