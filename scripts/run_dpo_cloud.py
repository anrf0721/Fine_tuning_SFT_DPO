"""
```
                里程碑五 云端 DPO 训练入口与验收标准实现解析

```

================================================================================

一、 云端 DPO 训练核心逻辑与流程

1. 双卡环境固化：CUDA_VISIBLE_DEVICES=0,1。
2. 以 SFT 云端 Adapter 为初始模型，读 configs/dpo_lora_cloud_zero2.yaml。
3. llamafactory-cli 自行拉 torchrun + ZeRO-2，完成全量偏好对齐。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准：DPO 训练能够正常完成
* 实现位置：模块入口 subprocess.run(..., check=True)

2. 验收标准：Adapter 能保存并重新加载
* 实现位置：YAML output_dir=finetuned/dpo_cloud_zero2

3. 验收标准：无 NaN / OOM
* 实现位置：云端 YAML 的 DeepSpeed ZeRO-2、bf16、双卡切分。

4. 验收标准：推理正常且相对 SFT 有改善空间
* 实现位置：由 eval_dpo_cloud.py 在 final_test 竞技场验证 Win Rate。


# ================================================================================
三、 最终返回的输出

* 进程退出码 0。
* 磁盘产物：finetuned/dpo_cloud_zero2/（LoRA 权重、训练日志）。

用法：
    python scripts/run_dpo_cloud.py
"""

import os
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "dpo_lora_cloud_zero2.yaml"

if __name__ == "__main__":
    subprocess.run(["llamafactory-cli", "train", str(CONFIG_PATH)], cwd=ROOT_DIR, check=True)
