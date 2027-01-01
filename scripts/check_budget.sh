#!/usr/bin/env bash
# Fail CI on library-size, peak-RAM, or latency regressions.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Thresholds sit above measured host numbers with CI headroom.
# The integrated engine includes Zapformer, vocabulary, punctuation, packs, and ITN,
# so the stripped library is larger than the original Zipformer-only build.
MAX_LIB_BYTES="${MAX_LIB_BYTES:-360448}"
MAX_RSS_KB="${MAX_RSS_KB:-98304}"
MAX_INFER_MS="${MAX_INFER_MS:-3000}"
MIN_RTFX="${MIN_RTFX:-4}"

if [[ ! -f libtinyvoice.so ]]; then
  echo "libtinyvoice.so missing; run make first" >&2
  exit 1
fi

STRIPPED="$(mktemp)"
cp libtinyvoice.so "$STRIPPED"
strip "$STRIPPED" 2>/dev/null || true
LIB_BYTES="$(wc -c < "$STRIPPED" | tr -d ' ')"
rm -f "$STRIPPED"
echo "budget: stripped libtinyvoice.so = ${LIB_BYTES} bytes (limit ${MAX_LIB_BYTES})"
if (( LIB_BYTES > MAX_LIB_BYTES )); then
  echo "library size regression: ${LIB_BYTES} > ${MAX_LIB_BYTES}" >&2
  exit 1
fi

./scripts/fetch_testdata.sh
CACHE_DIR="${TINYVOICE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/tinyvoice}"
MODEL="$CACHE_DIR/en-es-it-pt.tzf"
CLIP="$CACHE_DIR/jfk.wav"

if [[ ! -f "$MODEL" || ! -f "$CLIP" ]]; then
  echo "budget: model or clip unavailable; library-size check passed, skipping RAM/latency"
  exit 0
fi

BENCH_LOG="$(mktemp)"
./tinyvoice --model "$MODEL" --lang en --audio "$CLIP" --beam 4 --threads 1 --bench --json >/dev/null 2>"$BENCH_LOG"
cat "$BENCH_LOG"
INFER_MS="$(sed -n 's/.*infer=\([0-9.][0-9.]*\)ms.*/\1/p' "$BENCH_LOG" | tail -n1)"
RSS_MB="$(sed -n 's/.*peak_rss=\([0-9.][0-9.]*\)MB.*/\1/p' "$BENCH_LOG" | tail -n1)"
RTFX="$(sed -n 's/.*RTFx=\([0-9.][0-9.]*\)x.*/\1/p' "$BENCH_LOG" | tail -n1)"
rm -f "$BENCH_LOG"

if [[ -z "$INFER_MS" || -z "$RSS_MB" || -z "$RTFX" ]]; then
  echo "could not parse benchmark output" >&2
  exit 1
fi

RSS_KB="$(awk -v mb="$RSS_MB" 'BEGIN { printf "%d", mb * 1024 }')"
echo "budget: infer=${INFER_MS}ms rss=${RSS_MB}MB rtfx=${RTFX}x"
awk -v infer="$INFER_MS" -v max="$MAX_INFER_MS" 'BEGIN { exit !(infer+0 <= max+0) }' || {
  echo "latency regression: ${INFER_MS}ms > ${MAX_INFER_MS}ms" >&2
  exit 1
}
if (( RSS_KB > MAX_RSS_KB )); then
  echo "peak RAM regression: ${RSS_KB} KB > ${MAX_RSS_KB} KB" >&2
  exit 1
fi
awk -v rtfx="$RTFX" -v min="$MIN_RTFX" 'BEGIN { exit !(rtfx+0 >= min+0) }' || {
  echo "RTFx regression: ${RTFX} < ${MIN_RTFX}" >&2
  exit 1
}
echo "budget checks passed"
