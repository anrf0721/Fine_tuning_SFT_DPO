"""
```
                里程碑五 本地 DPO 训练入口与验收标准实现解析

```

================================================================================

一、 本地 DPO 训练核心逻辑与流程

1. 初始模型：
* YAML 指定基座 + adapter_name_or_path=finetuned/sft_local_3060，即以 SFT Adapter 为 DPO 起点。

2. 偏好数据：
* dataset=car_dpo_train、eval_dataset=car_dpo_validation，由里程碑四 jsonl 提供 chosen/rejected。

3. 训练拉起：
* llamafactory.cli train configs/dpo_lora_local_3060.yaml，本地 60-step QLoRA，pref_loss=sigmoid。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准：DPO 训练能够正常完成
* 实现位置：模块入口 subprocess.run(..., check=True)

2. 验收标准：模型或 Adapter 能保存并重新加载
* 实现位置：YAML output_dir=finetuned/dpo_local_3060

3. 验收标准：训练过程无 NaN / OOM
* 实现位置：4bit QLoRA、batch=1、grad_acc=8，适配 3060 6G；日志写入 trainer_log。

4. 验收标准：DPO 模型能推理，且 Bad Case 上有改善空间
* 实现位置：由 eval_dpo_local.py 在 final_test 上与 SFT 对战验证。


# ================================================================================
三、 最终返回的输出

* 进程退出码 0。
* 磁盘产物：finetuned/dpo_local_3060/（LoRA 权重、trainer_state、TensorBoard）。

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
