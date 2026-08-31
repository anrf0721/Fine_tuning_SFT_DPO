#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B-Instruct-2507}"
OUTPUT="${OUTPUT:-saves/evaluation/predictions.jsonl}"

uv run python scripts/run_api_eval.py \
  --base-url "${BASE_URL:-http://127.0.0.1:8000/v1}" \
  --model "$MODEL_NAME" \
  --output "$OUTPUT" \
  "$@"
