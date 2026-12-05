#!/bin/sh
set -eu
if [ "$#" -lt 2 ]; then
  echo "Usage: $0 MODEL.bin TOKENIZER_DIR [engine_bench options...]" >&2
  exit 2
fi
model=$1
tokenizer=$2
shift 2
bench=${ENGINE_BENCH:-build/engine_bench}
for backend in auto portable avx2; do
  "$bench" "$model" "$tokenizer" --backend "$backend" "$@"
done
