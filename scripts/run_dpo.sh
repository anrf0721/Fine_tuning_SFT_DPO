#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -d saves/qwen3-4b-lora-sft ]]; then
  echo "Missing saves/qwen3-4b-lora-sft; run run_sft.sh first." >&2
  exit 2
fi
uv run python scripts/prepare_data.py
uv run python scripts/validate_data.py --require-processed
uv run --extra autodl-train python scripts/check_environment.py --require-cloud --import-cloud

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
FORCE_TORCHRUN=1 \
uv run --extra autodl-train llamafactory-cli train configs/dpo_lora.yaml
