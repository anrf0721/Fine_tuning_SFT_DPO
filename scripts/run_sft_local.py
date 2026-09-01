"""本地 30-step QLoRA SFT 冒烟（RTX 3060 6G / Qwen3-0.6B）。

原理：
1. 读 configs/sft_lora_local_3060.yaml。
2. 调 llamafactory-cli 跑 30 step，验证链路与显存。
3. 权重落到 finetuned/sft_local_3060。

用法：
    python scripts/run_sft_local.py
"""

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "sft_lora_local_3060.yaml"

if __name__ == "__main__":
    cmd = [sys.executable, "-m", "llamafactory.cli", "train", str(CONFIG_PATH)]
    print("执行:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)
