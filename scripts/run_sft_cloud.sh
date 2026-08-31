#!/usr/bin/env bash

set -Eeuo pipefail

CONFIG_PATH="configs/sft_lora_cloud_zero2.yaml"
CLI_PATH="$(command -v llamafactory-cli || true)"

if [[ -z "${CLI_PATH}" ]]; then
    echo "Error: llamafactory-cli was not found on PATH." >&2
    echo "Activate the training environment before running this script." >&2
    exit 1
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "Error: training configuration was not found: ${CONFIG_PATH}" >&2
    exit 1
fi

if ! command -v torchrun >/dev/null 2>&1; then
    echo "Error: torchrun was not found on PATH." >&2
    exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "Error: nvidia-smi was not found on PATH." >&2
    exit 1
fi

echo "Using llamafactory-cli: ${CLI_PATH}"
echo "GPU information:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo "Starting cloud SFT training on GPUs 0 and 1..."

CUDA_VISIBLE_DEVICES=0,1 torchrun \
    --nproc_per_node=2 \
    "${CLI_PATH}" train "${CONFIG_PATH}"

echo "Cloud SFT training completed successfully."
