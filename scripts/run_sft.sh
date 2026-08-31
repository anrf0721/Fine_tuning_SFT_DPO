#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

uv run python scripts/prepare_data.py
uv run python scripts/validate_data.py --require-processed
uv run --extra autodl-train python scripts/check_environment.py --require-cloud --import-cloud

# FORCE_TORCHRUN makes LLaMA-Factory launch one process per visible GPU.
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
FORCE_TORCHRUN=1 \
uv run --extra autodl-train llamafactory-cli train configs/sft_lora.yaml
