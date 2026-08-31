# 汽车智能客服助手系统架构与工程落地规范书

## 1. 算力环境与两阶段落地路线

| 维度         | 阶段 A：本地轻量验证 (Smoke Test)                            | 阶段 B：云端全量微调 (Full Scale)                            |
| :----------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| **计算平台** | 单卡 RTX 3060 (6GB VRAM) + Windows 11                        | 双卡 vGPU-32GB * 2 + Linux (Ubuntu 22.04)                    |
| **基座模型** | Qwen2.5-1.5B-Instruct（验证优先）或 7B                       | Qwen2.5-7B-Instruct / 14B-Instruct                           |
| **量化微调** | QLoRA 4-bit (`load_in_4bit: true`) + Gradient Checkpointing  | BF16 全精度 LoRA (`fp16: false, bf16: true`)                 |
| **并行加速** | 禁用 DeepSpeed（规避 Windows 编译问题）                      | 启用 DeepSpeed ZeRO-2 (`torchrun` 双卡启动)                  |
| **批次累积** | `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 8~16` | `per_device_train_batch_size: 4`, `gradient_accumulation_steps: 2` |
| **截断长度** | `cutoff_len: 1024`                                           | `cutoff_len: 2048`                                           |
| **运行周期** | `max_steps: 30`（冒烟验证链路、Loss 下降与重载）             | 3~5 Epochs（全量 1920 样本充分收敛）                         |

---

## 2. 六大里程碑生命周期与验收门禁

### 2.1 里程碑一：构造 SFT 训练数据
- **输入**: 业务种子数据 `data/v2/seeds/train/*.jsonl`、`data/v2/seeds/validation/*.jsonl`、`data/v2/tool_schemas.json`。
- **任务**: 基于业务场景生成用户提问与客服回答；扩写语气多样性（精准陈述、急躁催促、口语残缺），保持原始业务规则不变；实现 Tool Call 六步交互协议闭环（识别槽位追问 → 客户补充 → assistant tool_calls → 业务系统回包 → 最终确认）。
- **输出**: `data/processed/sft_train.jsonl` (1920 条)、`data/processed/sft_validation.jsonl` (192 条)、构建脚本 `scripts/build_dataset.py`。
- **严格验收标准**:
  1. 数据能够被后续 SFT 训练程序（LLaMA-Factory）正常读取并注册到 `dataset_info.json`。
  2. 数据格式完全正确，不存在字段缺失或非法 JSON。
  3. 用户问题与对应业务场景基本一致。
  4. 客服回答严格覆盖 `required_facts`、`required_questions` 与 `required_actions`。
  5. 不得出现明显违反 `prohibited_actions` 的回答；当 `tool_required=true` 时，绝对不伪造业务系统查询结果。
  6. 随机抽检不存在大量重复、语义错误或明显低质量样本。

### 2.2 里程碑二：完成 SFT 模型训练
- **输入**: `sft_train.jsonl`、`sft_validation.jsonl`、自选基座模型。
- **任务**: 针对汽车售后 8 类场景进行 SFT 微调。配置 Tokenizer、LoRA/QLoRA、观察 loss 与 val_loss，保存模型及 Adapter。
- **输出**: 
  - 训练产出物落盘至 `finetuned/sft_model/`。
  - 本地配置 `configs/sft_lora_local_3060.yaml` 与云端配置 `configs/sft_lora_cloud_zero2.yaml`。
  - 本地启动脚本 `scripts/run_sft_local.ps1` 与云端启动脚本 `scripts/run_sft_cloud.sh`。
  - 训练 loss 记录与日志。
- **严格验收标准**:
  1. SFT 训练流程能够完整运行结束。
  2. 模型权重或 LoRA Adapter 能够正常保存并重新加载。
  3. 训练 loss 整体正常下降，绝对不存在 loss 为 `NaN` 等异常。
  4. 加载微调模型后能够正常进行文本生成。
  5. 对部分汽车客服测试问题进行人工测试，相比原始基座模型表现出显著的业务客服特征。

### 2.3 里程碑三：评估 SFT 模型
- **输入**: SFT 后的模型、`data/processed/sft_validation.jsonl` 验证数据、业务卡片规则。
- **任务**: **使用 vLLM 对模型进行部署**，暴露 OpenAI 兼容接口；**利用 EvalScope 对 SFT 模型进行自动化批量评估**。
- **输出**: 各业务场景评估得分、SFT 评估分析报告、导出的典型缺陷集 `eval/bad_cases_sft.jsonl`。
- **严格验收标准**:
  1. 采用统一流程批量测试模型，测试数据严禁使用 SFT 训练集。
  2. 产出可解释的评估结果与数据指标。
  3. 能够明确归纳总结 SFT 模型当前主要存在的问题。
  4. 整理出一批覆盖未充分追问、违规承诺、虚假查询的典型 Bad Case。

### 2.4 里程碑四：构造 DPO 偏好数据
- **输入**: SFT 后的模型、SFT 阶段沉淀的 Bad Case、原始 `train` 种子数据、用户 Prompt。
- **任务**: 使用 SFT 后的模型对同一用户问题进行多次随机采样（生成多组候选回答），结合业务规则、断言或 Judge 进行对比，优选者设为 `chosen`，劣质者设为 `rejected`。
- **输出**: `data/processed/dpo_train.jsonl`、采样生成与配对脚本 `scripts/build_dpo_pairs.py`。
- **严格验收标准**:
  1. 数据能够被 DPOTrainer 或训练框架正常加载。
  2. chosen 和 rejected 严格对应完全相同的用户输入问题。
  3. chosen 整体质量明显优于 rejected，且**绝不能仅因“回答更长”而被判定为更优（杜绝长度偏见）**。
  4. 数据集中**必须包含一定数量直接来自 SFT Bad Case 的真实样本**。
  5. 随机抽检能够明确判断出 chosen 显著优于 rejected。

### 2.5 里程碑五：完成 DPO 模型训练
- **输入**: SFT 后的初始模型、`dpo_train.jsonl`、DPO 超参数配置。
- **任务**: 配置 DPOTrainer、Reference Model、`pref_beta`、学习率与优化器，微调模型消除 Bad Case 倾向并强化业务规则遵循。
- **输出**: DPO 后的权重资产落盘至 `finetuned/dpo_model/`、训练代码、配置文件 `configs/dpo_lora_cloud.yaml`、启动脚本 `scripts/run_dpo_cloud.sh`。
- **严格验收标准**:
  1. DPO 训练流程完整闭环运行。
  2. 模型与 Adapter 正常保存并重新加载。
  3. 训练过程无 `NaN`，双卡运行无显存溢出（OOM）。
  4. DPO 模型能够正常加载并执行推理。
  5. 人工测试确认模型基础问答能力无退化。
  6. 在 SFT 阶段暴露的典型 Bad Case 上观察到明确的纠正与改善。

### 2.6 里程碑六：评估 DPO 模型
- **输入**: SFT 最终模型、DPO 最终模型、**严格隔离的测试集 `data/v2/seeds/final_test/`**、统一评估规则。
- **任务**: 以 SFT 模型为 Baseline，在同一套测试问题、一致的生成超参数（贪婪解码）和统一 Judge 规则下进行盲测比对。
- **输出**: SFT 与 DPO 评测对比报告、DPO 相对 SFT 的 Win Rate、典型 Good Case 与 Bad Case 分析、项目总结报告。
- **严格验收标准**:
  1. SFT 和 DPO 模型必须在同一套最终测试数据上完成评估。
  2. `final_test` 数据绝对未参与任何前序训练、参数调整或负样本采集。
  3. 产出两者的量化对比指标与各业务场景细分胜率。
  4. 清晰展示 DPO 优于 SFT 的案例，并归因仍然存在的剩余 Bad Case。
  5. **终审回答核心命题：DPO 是否在不明显破坏 SFT 基础能力的情况下，使模型更加符合汽车客服业务规则和回答偏好**。

---

## 3. 目录职责规范与工具链调用边界

```text
customer_service_agent/
├── configs/                          # 训练参数（本地 3060 与云端双卡严格拆分）
│   ├── sft_lora_local_3060.yaml      # 本地 3060 4-bit 验证配置
│   ├── sft_lora_cloud_zero2.yaml     # 云端 SFT ZeRO-2 生产微调配置
│   └── dpo_lora_cloud.yaml           # 云端 DPO 偏好对齐训练配置
├── data/
│   ├── v2/
│   │   ├── seeds/                    # 原始只读业务种子
│   │   │   ├── train/                # SFT / DPO 训练源
│   │   │   ├── validation/           # 验证与 Bad Case 挖掘源
│   │   │   └── final_test/           # 终审评估独立测试集（绝不泄漏）
│   │   └── tool_schemas.json         # 业务工具定义
│   └── processed/                    # 脚本清洗构建的数据集
│       ├── sft_train.jsonl
│       ├── sft_validation.jsonl
│       └── dpo_train.jsonl
├── docs/                             # 系统规范书与业务图纸
│   └── architecture_design.md
├── eval/                             # 评测体系与沉淀资产
│   ├── bad_cases_sft.jsonl           # M3 沉淀的负样本
│   └── final_comparison_report.json # M6 最终量化对比报告
├── finetuned/                        # 模型与权重输出（Git 忽略）
│   ├── sft_model/                    # SFT 产出
│   └── dpo_model/                    # DPO 产出
└── scripts/                          # 全流程可执行流水线
    ├── build_dataset.py              # M1 数据构建与质检
    ├── verify_milestone_1.py         # M1 自动化验收工具
    ├── run_sft_local.ps1             # M2 本地验证入口 (Windows)
    ├── run_sft_cloud.sh              # M2 云端全量入口 (Linux)
    ├── evaluate_sft.py               # M3 vLLM+EvalScope 评估
    ├── build_dpo_pairs.py            # M4 DPO 采样与配对
    ├── run_dpo_cloud.sh              # M5 DPO 训练入口 (Linux)
    └── evaluate_final.py             # M6 终审盲测与 Win Rate 统计