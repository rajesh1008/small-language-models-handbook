#!/bin/sh
# Convert a hashed safetensors dir to F16 GGUF, then optionally quantise to a NEW path.
# Refuses to overwrite F16 unless FORCE_F16=1. Does not start if you should wait on the queue.
set -eu
CONVERT=${CONVERT_HF_TO_GGUF:-/home/box/tools/llamaconv/convert_hf_to_gguf.py}
SRC=${1:-}
F16=${2:-}
QOUT=${3:-}
QTYPE=${4:-}
if [ -z "$SRC" ] || [ -z "$F16" ]; then
  echo "usage: convert_and_quantize.sh SRC_DIR F16_OUT [QUANT_OUT QUANT_TYPE]" >&2
  exit 2
fi
if [ ! -d "$SRC" ]; then
  echo "missing source dir: $SRC" >&2
  exit 2
fi
# refuse a lone pickle as source
if ls "$SRC"/*.pkl >/dev/null 2>&1 && ! ls "$SRC"/*.safetensors >/dev/null 2>&1; then
  echo "refusing pickle-only source" >&2
  exit 2
fi
if [ -e "$F16" ] && [ "${FORCE_F16:-0}" != "1" ]; then
  echo "refusing to overwrite $F16 (set FORCE_F16=1 to override)" >&2
  exit 2
fi
python3 "$CONVERT" "$SRC" --outfile "$F16" --outtype f16
if [ -n "$QOUT" ]; then
  if [ -e "$QOUT" ]; then
    echo "refusing to overwrite $QOUT" >&2
    exit 2
  fi
  QUANT=${LLAMA_QUANTIZE:-/home/box/tools/ollama/lib/ollama/llama-quantize}
  "$QUANT" "$F16" "$QOUT" "$QTYPE"
fi
echo "ok"
