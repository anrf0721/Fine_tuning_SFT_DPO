"""
author: anrf
date:8/31/2026
desc:
"""
import os
import subprocess
import sys
from pathlib import Path
import torch

# 1. 自动挂载国内镜像（在 Python 代码内部写不会触发 Aider 爬取 Bug）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "sft_lora_local_3060.yaml"
OUTPUT_DIR = ROOT_DIR / "finetuned" / "sft_local_3060"


def check_gpu():
    print("=== 1. 检查本地 GPU 硬件环境 ===")
    if not torch.cuda.is_available():
        print("[错误] 未检测到可用的 CUDA 设备，请确认 PyTorch CUDA 版本与显卡驱动！")
        sys.exit(1)

    device_count = torch.cuda.device_count()
    device_name = torch.cuda.get_device_name(0)
    total_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"检测到 GPU: {device_name} (共 {device_count} 张卡)")
    print(f"显存容量: {total_mem:.2f} GB")


def run_training():
    print("\n=== 2. 调起 LLaMA-Factory 执行 30 步微调验证 ===")
    cmd = [
        "llamafactory-cli",
        "train",
        str(CONFIG_PATH),
    ]
    print(f"执行命令: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n[错误] 训练异常退出，退出码: {result.returncode}")
        sys.exit(result.returncode)


def check_artifacts():
    print("\n=== 3. 检查 LoRA 权重生成状态 ===")
    adapter_weights = OUTPUT_DIR / "adapter_model.safetensors"
    adapter_config = OUTPUT_DIR / "adapter_config.json"

    if adapter_weights.exists() and adapter_config.exists():
        print(f"[成功] 验证闭环达成！LoRA 权重已成功保存至: {OUTPUT_DIR}")
        print(f" - {adapter_weights.name}")
        print(f" - {adapter_config.name}")
    else:
        print(f"[警告] 训练命令已结束，但未在 {OUTPUT_DIR} 下找到预期的 LoRA 产物。")


if __name__ == "__main__":
    check_gpu()
    run_training()
    check_artifacts()