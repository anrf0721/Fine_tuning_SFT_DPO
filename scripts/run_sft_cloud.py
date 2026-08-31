import os
import subprocess
import sys
from pathlib import Path

# 指定使用 0 和 1 号卡
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "sft_lora_cloud_zero2.yaml"

if __name__ == "__main__":
    # 检测到多卡时 llamafactory-cli 会自动拉起 torchrun，切勿重复嵌套
    cmd = [
        "llamafactory-cli",
        "train",
        str(CONFIG_PATH),
    ]
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)