"""云端 SFT 全量训练（AutoDL 双卡 / ZeRO-2 / Qwen2.5-7B / 3 Epochs）。

原理：
1. 固定 CUDA_VISIBLE_DEVICES=0,1。
2. llamafactory-cli 检测到多卡会自己拉 torchrun，不要再套一层。
3. 配置见 configs/sft_lora_cloud_zero2.yaml。

用法：
    python scripts/run_sft_cloud.py
"""

import os
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "sft_lora_cloud_zero2.yaml"

if __name__ == "__main__":
    subprocess.run(["llamafactory-cli", "train", str(CONFIG_PATH)], cwd=ROOT_DIR, check=True)
