#!/usr/bin/env bash
# Chapter 2: your first local chat, step by step. Safe to re-run.
set -euo pipefail
MODEL="${1:-qwen3:4b}"
if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama not found. Install it first (see Chapter 2, step 6)." >&2; exit 1
fi
if ! curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "Ollama server not running; starting it in the background."
  (ollama serve >/tmp/ollama.log 2>&1 &); sleep 3
fi
ollama pull "$MODEL"
ollama list
time ollama run "$MODEL" "In one sentence, what does a lift door operator do?"
