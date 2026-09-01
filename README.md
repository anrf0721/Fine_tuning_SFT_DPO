# 小鹏官方智能客服「小P」训练与评测流水线

面向汽车售后 8 类场景，用 SFT + DPO 把通用大模型对齐成官方客服「小P」。全程双轨：本地 3060 冒烟打通链路，云端 AutoDL 双卡产出达标权重。

人设：小鹏汽车官方 AI 智能客服顾问「小P」；服务对象称「鹏友」；回答必须满足 7 维质检（小P/鹏友/温馨提示、分点、facts、追问、actions、禁虚构承诺）。

## 架构思维导图

```mermaid
mindmap
  root((小P 智能客服))
    业务定位
      官方人设 小P
      服务对象 鹏友
      7维质检
        人设三要素
        分点解答
        required_facts
        required_questions
        required_actions
        prohibited_actions
        完整度
    双轨算力
      本地冒烟
        RTX 3060 6G
        Qwen3-0.6B
        4bit QLoRA
        SFT 30 step / DPO 60 step
        Transformers+PEFT
      云端生产
        AutoDL 双卡 32G x2
        Qwen2.5-7B-Instruct
        ZeRO-2 LoRA 3 Epochs
        PyTorch 2.5.1 CUDA 12.4
        HF 双卡 默认 / vLLM 可选
    数据层
      seeds/train
      seeds/validation
      seeds/final_test 隔离
      tool_schemas.json
      processed
        sft_train.jsonl 9000
        sft_validation.jsonl 1000
        dpo_train.jsonl
        dpo_validation.jsonl
    六里程碑
      M1 构造SFT
        scripts/build_dataset.py
      M2 训练SFT
        run_sft_local.py
        run_sft_cloud.py
        configs/sft_lora_*.yaml
      M3 评估SFT
        eval_sft_local.py
        eval_sft_cloud.py
        sft_bad_cases.jsonl
      M4 构造DPO
        build_dpo_dataset_local.py
        build_dpo_dataset_cloud.py
      M5 训练DPO
        run_dpo_local.py
        run_dpo_cloud.py
        configs/dpo_lora_*.yaml
      M6 终评竞技场
        eval_dpo_local.py
        eval_dpo_cloud.py
        arena_report.html
    产物
      finetuned/sft_local_3060
      finetuned/sft_cloud_zero2
      finetuned/dpo_local_3060
      finetuned/dpo_cloud_zero2
      EvalScope HTML
      Win Rate 报告
```

```text
customer_service_agent/
├── configs/                      # 训练 YAML，本地/云端严格拆分
│   ├── sft_lora_local_3060.yaml  # 0.6B 4bit 30-step
│   ├── sft_lora_cloud_zero2.yaml # 7B ZeRO-2 3 epoch
│   ├── dpo_lora_local_3060.yaml  # 60-step 接 SFT adapter
│   └── dpo_lora_cloud_zero2.yaml
├── data/
│   ├── v2/seeds/{train,validation,final_test}/
│   ├── v2/tool_schemas.json
│   ├── dataset_info.json         # LLaMA-Factory 注册
│   └── processed/                # 脚本产出
├── finetuned/                    # LoRA 权重（Git 忽略）
├── scripts/                      # 六里程碑入口
└── 尚硅谷大模型技术之智能汽车客服助手.md
```

`final_test` 只在里程碑六使用，禁止混入训练、调参、Bad Case 采集。

## 环境

**本地（Windows / RTX 3060 6G）**

```powershell
cd "C:\python file\kb_0515\customer_service_agent"
uv sync --extra local
```

基座默认 `E:/尚硅谷/software/model_qwen3_06B`。PyTorch `2.5.1+cu121`。不要在 Windows 装 DeepSpeed / vLLM。

**云端（AutoDL：PyTorch 2.5.1 / Python 3.12 / CUDA 12.4 / 双卡 32G）**

把项目放到 `/root/autodl-tmp/customer_service_agent`，基座放到 `/root/autodl-tmp/Qwen2.5-7B-Instruct`。评测默认 `--backend hf`（`device_map=auto`），兼容当前 CUDA 12.4 驱动；只有驱动足够新才用 `--backend vllm`。

## 本地轨（冒烟，打通链路）

```powershell
# M1 构造 SFT 数据：train 9000 / val 1000
python scripts/build_dataset.py

# M2 本地 30-step QLoRA
python scripts/run_sft_local.py

# M3 EvalScope 7 维评测，沉淀 Bad Case
python scripts/eval_sft_local.py --limit 5
python scripts/eval_sft_local.py

# M4 用 SFT 模型采样，打分选 chosen/rejected
python scripts/build_dpo_dataset_local.py --limit 10 --samples-per-prompt 4

# M5 本地 60-step DPO（需已有 finetuned/sft_local_3060）
python scripts/run_dpo_local.py

# M6 EvalScope 竞技场：同一套 final_test，SFT vs DPO
python scripts/eval_dpo_local.py --limit 2
python scripts/eval_dpo_local.py
```

本地目标是代码逻辑、显存、坏例特征，不要求合格率 80%。

## 云端轨（全量，对齐生产）

```bash
cd /root/autodl-tmp/customer_service_agent

# M1 若数据未同步，先生成
python scripts/build_dataset.py

# M2 双卡 ZeRO-2 SFT 3 epoch
python scripts/run_sft_cloud.py

# M3 评测（默认 HF 双卡）
CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_sft_cloud.py --backend hf --limit 5
CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_sft_cloud.py --backend hf

# M4 全量偏好对
CUDA_VISIBLE_DEVICES=0,1 python scripts/build_dpo_dataset_cloud.py --target-pairs 10000

# M5 DPO
python scripts/run_dpo_cloud.py

# M6 竞技场终评
CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_dpo_cloud.py --backend hf --limit 5
CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_dpo_cloud.py --backend hf
```

云端目标：业务合格率 ≥ 80%，并给出 SFT vs DPO Win Rate 报告。

## 关键产出

| 阶段 | 文件 |
| --- | --- |
| M1 | `data/processed/sft_train.jsonl`、`sft_validation.jsonl` |
| M2 | `finetuned/sft_local_3060` 或 `finetuned/sft_cloud_zero2` |
| M3 | `sft_eval_report.json`、`sft_bad_cases.jsonl`、`evalscope_output/reports/report.html` |
| M4 | `dpo_train.jsonl`、`dpo_validation.jsonl`、`dpo_samples.jsonl` |
| M5 | `finetuned/dpo_local_3060` 或 `finetuned/dpo_cloud_zero2` |
| M6 | `evalscope_arena_*/arena_report.html`、`evalscope_report.html`、`dpo_vs_sft_*.json` |

## 依赖边界

- 默认 `uv sync`：数据处理（jsonschema、pyyaml）。
- `uv sync --extra local`：Windows 训练+评测（cu121 PyTorch、transformers、peft、evalscope、bitsandbytes）。
- 云端评测栈走 AutoDL 镜像自带的 PyTorch 2.5.1 + 按需 `evalscope` / `peft`；不要和本地 extra 混合同步。
