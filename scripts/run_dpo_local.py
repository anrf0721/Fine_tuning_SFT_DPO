"""本地 60-step QLoRA DPO 冒烟（RTX 3060 6G / 接 SFT adapter）。

原理：
1. 读 configs/dpo_lora_local_3060.yaml（基座 + finetuned/sft_local_3060）。
2. 调 llamafactory-cli 跑 60 step，验证偏好对齐链路。
3. 权重落到 finetuned/dpo_local_3060。

用法：
    python scripts/run_dpo_local.py
"""

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "dpo_lora_local_3060.yaml"

if __name__ == "__main__":
    cmd = [sys.executable, "-m", "llamafactory.cli", "train", str(CONFIG_PATH)]
    print("执行:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)
