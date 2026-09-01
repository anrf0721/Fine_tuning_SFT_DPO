"""
```
                里程碑二 本地 SFT 训练入口与验收标准实现解析

```

================================================================================

一、 本地 SFT 训练核心逻辑与流程

1. 训练配置加载：
* 读取 configs/sft_lora_local_3060.yaml（基座 Qwen3-0.6B、dataset=car_sft_demo、QLoRA 4bit、max_steps=30）。

2. 训练框架拉起：
* 以当前解释器调用 llamafactory.cli train，工作目录固定为项目根，保证 dataset_dir=data 能找到 sft_train.jsonl。

3. 权重落盘：
* LLaMA-Factory 把 LoRA Adapter 写到 finetuned/sft_local_3060，并产出 trainer_log / TensorBoard 事件。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准：SFT 训练流程能够完整运行结束
* 实现位置：模块入口 if __name__ == "__main__"
* 具体实现机制：subprocess.run(..., check=True) 阻塞直到 llamafactory-cli 退出；非 0 立即失败。

2. 验收标准：模型权重或 Adapter 能够正常保存和重新加载
* 实现位置：YAML output_dir / overwrite_output_dir
* 具体实现机制：训练结束后 Adapter 落到 finetuned/sft_local_3060，后续评测用 PeftModel.from_pretrained 加载。

3. 验收标准：训练 loss 整体能够正常下降，不存在 NaN
* 实现位置：YAML logging_steps / report_to=tensorboard
* 具体实现机制：每 5 step 打日志，TensorBoard 事件写入 output_dir/runs。

4. 验收标准：加载后能够正常文本生成，并表现出客服特征
* 实现位置：本脚本产出权重，由 eval_sft_local.py / check_tool_calls.py 验证生成能力。


# ================================================================================
三、 最终返回的输出

* 进程退出码 0 表示训练跑通。
* 磁盘产物：finetuned/sft_local_3060/（adapter_model.safetensors、adapter_config.json、trainer_state.json、trainer_log.jsonl、TensorBoard）。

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
