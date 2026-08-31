#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

uv run --extra autodl-infer python scripts/check_environment.py --require-cloud --import-cloud

# vLLM chooses its supported torch/CUDA matrix in the inference environment.
# Keep tensor parallelism at two for the two visible 32 GB cards.
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
API_PORT="${API_PORT:-8000}" \
uv run --extra autodl-infer llamafactory-cli api configs/infer_vllm.yaml \
  vllm_enforce_eager=true \
  vllm_gpu_util="${VLLM_GPU_UTIL:-0.85}" \
  vllm_maxlen="${VLLM_MAXLEN:-4096}" \
  vllm_config='{"tensor_parallel_size":2,"enable_lora":true}'
