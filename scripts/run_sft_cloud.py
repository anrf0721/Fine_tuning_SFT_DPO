"""
```
                里程碑二 云端 SFT 训练入口与验收标准实现解析

```

================================================================================

一、 云端 SFT 训练核心逻辑与流程

1. 双卡环境固化：
* 强制 CUDA_VISIBLE_DEVICES=0,1，避免 AutoDL 空串导致 DeepSpeed 起不来。

2. 训练配置加载：
* 读取 configs/sft_lora_cloud_zero2.yaml（Qwen2.5-7B、ZeRO-2、3 epoch、dataset=car_sft_demo）。

3. 多卡拉起：
* 直接调用 llamafactory-cli train；框架检测到多卡会自己起 torchrun，禁止再套一层。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准：SFT 训练流程能够完整运行结束
* 实现位置：模块入口 subprocess.run(..., check=True)

2. 验收标准：Adapter 能保存并重新加载
* 实现位置：YAML output_dir=finetuned/sft_cloud_zero2

3. 验收标准：训练 loss 可观察、无 NaN
* 实现位置：YAML logging_steps / eval_steps / report_to=tensorboard，验证集由 val_size=0.1 切分。

4. 验收标准：加载后能生成并具备客服特征
* 实现位置：由 eval_sft_cloud.py 在云端加载 Adapter 做 7 维评测。


# ================================================================================
三、 最终返回的输出

* 进程退出码 0。
* 磁盘产物：finetuned/sft_cloud_zero2/（LoRA 权重、训练日志、TensorBoard）。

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
