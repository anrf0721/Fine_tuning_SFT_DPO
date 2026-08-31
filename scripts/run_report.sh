#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

uv run python scripts/evaluate.py \
  --sft-predictions "${SFT_PREDICTIONS:-saves/evaluation/sft_predictions.jsonl}" \
  --dpo-predictions "${DPO_PREDICTIONS:-saves/evaluation/dpo_predictions.jsonl}" \
  --allow-order \
  --output "${REPORT:-saves/evaluation/sft_vs_dpo.json}"
