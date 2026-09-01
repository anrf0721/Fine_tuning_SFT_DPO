# 智能汽车客服助手训练与评测流水线

本目录提供从 `data/v2/seeds/` 和 `data/v2/tool_schemas.json` 生成数据、运行 LLaMA-Factory SFT/DPO、调用 vLLM 评测以及汇总 SFT vs DPO 指标的最小闭环。

## 先在本地运行

本地 Windows 不需要下载大模型即可完成数据处理、格式校验、规则基线评测和工具调用计划演示：

```powershell
cd "C:\python file\kb_0515\customer_service_agent"
uv sync --extra local
uv run python scripts/check_environment.py
uv run python scripts/prepare_data.py
uv run python scripts/validate_data.py --require-processed
uv run python scripts/local_demo.py --seed-id cat4_booking_001
uv run python scripts/evaluate.py --backend rule --output saves/evaluation/local_rule_report.json
```

也可以一键执行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_local_demo.ps1
```

本机当前的验证边界是：PyTorch `2.5.1+cu121`、1 张 RTX 3060 6GB；不能代表 AutoDL 双卡训练性能。`check_environment.py` 会明确显示 `deepspeed`、`vllm` 和 `llamafactory` 的可用状态。

## 生成的数据

`python scripts/prepare_data.py` 输出到 `data/processed/`：

- `sft_train.jsonl`: 640 条，ShareGPT 格式，含相关工具的完整 `function_call -> observation -> assistant` 格式演示。
- `sft_validation.jsonl`: 64 条，只用于训练期间评估。
- `dpo_train.jsonl`: 640 条 chosen/rejected 偏好对。
- `dpo_validation.jsonl`: 64 条 DPO 验证对。
- `final_test_prompts.jsonl`: 160 条最终测试提示，只有训练和调参完成后才使用。
- `dataset_info.json`: LLaMA-Factory 数据注册文件。

原始种子只有业务约束，没有人工生成的完整回答，因此脚本生成的回答和 DPO 对是透明的 bootstrap 基线。正式 DPO 前，应使用 SFT 模型采样并由业务/安全标注人员审核 chosen/rejected，替换 `dpo_train.jsonl` 和 `dpo_validation.jsonl`；不要把占位工具结果当成真实业务结果。

## LLaMA-Factory 配置

现有 `LLaMA-Factory/` 已是 `https://github.com/hiyouga/LLaMA-Factory.git` 的浅克隆，版本为 `0.9.6.dev0`。项目的 `pyproject.toml` 将它配置为本地 editable source；不需要再次克隆。

配置文件：

- `configs/sft_lora.yaml`: Qwen3 4B LoRA SFT，默认使用 ZeRO-2。
- `configs/sft_qlora.yaml`: Qwen3 8B 4-bit QLoRA 参考配置。
- `configs/dpo_lora.yaml`: 从 SFT adapter 继续 DPO 的参考配置。
- `configs/infer_huggingface.yaml`: HuggingFace 推理配置。
- `configs/infer_vllm.yaml`: vLLM API 配置。
- `configs/deepspeed_zero2.json` / `deepspeed_zero3.json`: DeepSpeed 配置。

Qwen3 训练和推理固定使用 `template: qwen3_nothink`、`enable_thinking: false`。工具样本按每条 seed 的 `tool_name` 只注入一个工具，避免 55 个全量 schema 挤占上下文。

## 上传 AutoDL 后：训练环境

建议 AutoDL 镜像使用 Linux x86_64、Python 3.11 或 3.12，并在项目根目录运行：

```bash
cd /path/to/customer_service_agent
uv sync --extra autodl-train
uv run python scripts/check_environment.py --require-cloud --import-cloud
uv run python scripts/validate_configs.py
```

首次双卡 SFT：

```bash
chmod +x scripts/*.sh
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_sft.sh
```

脚本会重新生成并校验数据，然后使用 `FORCE_TORCHRUN=1` 启动每张可见 GPU 一个进程。`configs/sft_lora.yaml` 的有效全局 batch 是 `2 cards x 1 per-device x 8 accumulation = 16`。如果显存不足，先把 `cutoff_len` 改为 1536 或增加 gradient accumulation；不要把最终测试集混入训练。

若选择 8B QLoRA，先复制一份配置为自己的实验版本并确认模型名、显存和 bitsandbytes，再执行：

```bash
uv run --extra autodl-train llamafactory-cli train configs/sft_qlora.yaml
```

DPO 必须在 SFT adapter 确实生成后执行：

```bash
# 先用业务审核后的 chosen/rejected 替换 data/processed/dpo_*.jsonl
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_dpo.sh
```

DPO 配置默认使用 LoRA adapter 的 base model 作为 reference 逻辑，不额外加载完整 reference model。若改用 `ref_model`，需重新核算每卡显存；也可在显存紧张时评估 `pref_loss: simpo`/`orpo` 的实验方案，但这不是普通 DPO 的等价替换。

## 上传 AutoDL 后：推理与最终评测

vLLM 和 DeepSpeed 对 Torch/torchvision 的版本矩阵不同，`pyproject.toml` 已将 `autodl-train` 与 `autodl-infer` 标为互斥 extra。推荐在 AutoDL 建第二个推理环境：

```bash
cd /path/to/customer_service_agent
uv venv .venv-infer --python 3.12
uv sync --extra autodl-infer --python .venv-infer/bin/python
uv run --python .venv-infer/bin/python python scripts/check_environment.py --require-cloud --import-cloud
```

启动两卡 vLLM/OpenAI 兼容 API：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_vllm_api.sh
```

然后在另一个终端对 **同一份** `final_test_prompts.jsonl` 生成 SFT 和 DPO 结果。先改 `configs/infer_vllm.yaml` 中的 `adapter_name_or_path`，或用两个独立模型/adapter 路径分别运行 API：

```bash
MODEL_NAME=Qwen/Qwen3-4B-Instruct-2507 \
OUTPUT=saves/evaluation/sft_predictions.jsonl \
bash scripts/run_api_eval.sh

# 修改 API 当前加载的 adapter 为 DPO adapter 后再运行
MODEL_NAME=Qwen/Qwen3-4B-Instruct-2507 \
OUTPUT=saves/evaluation/dpo_predictions.jsonl \
bash scripts/run_api_eval.sh

uv run python scripts/evaluate.py \
  --sft-predictions saves/evaluation/sft_predictions.jsonl \
  --dpo-predictions saves/evaluation/dpo_predictions.jsonl \
  --output saves/evaluation/sft_vs_dpo.json
```

评测脚本计算 required facts/questions/actions 覆盖率、安全前置、工具命中、prohibited actions 命中率、总分，以及 DPO 相对 SFT 的胜率。它不执行真实工具，也不会把模型输出中的工具名当成真实系统成功；需要工具参数合法性时，应对 `tool_calls` 另做 JSON Schema 校验并接入沙盒执行器。

## 里程碑三：SFT 模型评测（evalscope）

两份独立评测脚本，技术栈均为 **evalscope 1.x 官方框架**（`TaskConfig` / 自定义 `ModelAPI` 后端 / `GeneralQAAdapter` 子类 / `run_task`），7 维业务质检（required_facts / required_questions / required_actions / 违禁拦截 / 人设合规 / 分点格式 / 回答完整度）注册为 `xiaopeng_rules` benchmark 的 `business_rules` 指标，对齐验收标准第 4 章。

- 本地版 `scripts/eval_sft_local.py`：transformers + LoRA 推理后端（3060 6G 可跑），输出 `data/processed/sft_eval_report.json`（合格率/7 维度/场景得分分布）、`sft_bad_cases.jsonl`（DPO rejected 池）、`evalscope_output/`（官方 JSON/HTML 报告）。
- 云端版 `scripts/eval_sft_cloud.py`：vLLM 后端（`enable_lora` + `LoRARequest` 挂载 `finetuned/sft_cloud_zero2`），其余与本地版一致；云端环境先 `uv sync --extra autodl-eval`。

```powershell
# 本地抽检 / 全量
python scripts/eval_sft_local.py --limit 5
python scripts/eval_sft_local.py                 # 全量 1000 条约 3.5 小时（13s/条）
# 只评测基座 / 指定起止
python scripts/eval_sft_local.py --no-adapter
python scripts/eval_sft_local.py --offset 100 --limit 50
```

```bash
# AutoDL 双卡
CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_sft_cloud.py --limit 10
CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_sft_cloud.py
```

## 里程碑四：构造 DPO 偏好数据

两份独立构造脚本，打分与配对逻辑完全一致（8 维业务规则：required_facts / required_questions / required_actions / 违禁拦截 / 人设合规 / 分点格式 / 回答完整度 / 工具调用），同问题内取最高分为 `chosen`、分数差 >= `--min-score-gap`（默认 1）的低分为 `rejected`，避免"几乎没有区别"的弱偏好对。差异只在推理后端与默认规模：

- 本地版 `scripts/build_dpo_dataset_local.py`：transformers + PEFT 单卡采样（3060 6G 可跑，默认基座 `Qwen3-0.6B`、adapter `finetuned/sft_local_3060`），用于链路打通与 Bad Case 特征调试。
- 云端版 `scripts/build_dpo_dataset_cloud.py`：vLLM 双卡 `n` 次并行采样（默认基座 `Qwen2.5-7B-Instruct`、adapter `finetuned/sft_cloud_zero2`，`--tensor-parallel-size 2`），用于全量 10000 对生产数据。

- 问题来源 `--source`：`mixed`（默认，SFT Bad Case 全量优先 + train 种子补齐）、`bad`、`train`。
- 采样参数：`--samples-per-prompt`（默认 6）、`--temperature`（默认 0.9）、`--seed` 可复现。
- 切分：按问题维度 `--val-ratio 0.1`。

```powershell
# 本地小规模验证（Bad Case + train 混合）
python scripts/build_dpo_dataset_local.py --limit 10 --samples-per-prompt 4
# 本地只用 Bad Case 生成高密度偏好对
python scripts/build_dpo_dataset_local.py --source bad --target-pairs 200 --samples-per-prompt 6
```

```bash
# AutoDL 双卡全量
CUDA_VISIBLE_DEVICES=0,1 python scripts/build_dpo_dataset_cloud.py --limit 10
CUDA_VISIBLE_DEVICES=0,1 python scripts/build_dpo_dataset_cloud.py --target-pairs 10000 --samples-per-prompt 6
CUDA_VISIBLE_DEVICES=0,1 python scripts/build_dpo_dataset_cloud.py --source bad --samples-per-prompt 8
```

输出（LLaMA-Factory ShareGPT 格式，DPOTrainer 可直接加载）：

- `data/processed/dpo_train.jsonl`：ShareGPT pairwise（conversations + chosen + rejected）。
- `data/processed/dpo_validation.jsonl`：按问题切出的约 10% 验证对。
- `data/processed/dpo_samples.jsonl`：采样原文。

## 里程碑六：评估 DPO 模型（SFT vs DPO）

两份终评脚本，测试集固定 `data/v2/seeds/final_test`（160 条，未参与训练）。同一问题、贪婪解码，分别跑 SFT / DPO LoRA，用 7 维规则打分后算 Win Rate。

- 本地版 `scripts/eval_dpo_local.py`：transformers + PEFT，先评 SFT 再评 DPO，适配 3060 6G。
- 云端版 `scripts/eval_dpo_cloud.py`：默认 `--backend hf`（兼容 AutoDL CUDA 12.4）；驱动足够新时可用 `--backend vllm`。

```powershell
python scripts/eval_dpo_local.py --limit 5
python scripts/eval_dpo_local.py
```

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_dpo_cloud.py --backend hf --limit 5
CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_dpo_cloud.py --backend hf
```

输出：

- `data/processed/dpo_vs_sft_local.json` / `dpo_vs_sft_cloud.json`：合格率、均分、Win Rate、分场景对比。
- `dpo_good_cases_*.jsonl`：DPO 优于 SFT 的案例。
- `dpo_bad_cases_*.jsonl`：DPO 仍不合格的坏例。
- `dpo_vs_sft_*_details.jsonl`：逐条明细。

## 依赖边界

- 默认 `uv sync` 只安装 `jsonschema` 和 `pyyaml`，适合数据处理。
- `uv sync --extra local` 是 Windows/本地 demo+评测栈（cu121 PyTorch、transformers、peft、evalscope、bitsandbytes）。
- `uv sync --extra autodl-eval` 安装云端评测栈（vLLM、evalscope、transformers、peft）。
- 不要在 Windows 默认环境安装 DeepSpeed/vLLM，也不要把 `local` 与 `autodl-eval` 同时同步。

## 当前验证结果

已在本地完成：

- 原始 split 与 manifest 校验：train 640、validation 64、final_test 160。
- 工具注册表校验：55 个工具，required 字段与参数 schema 可解析。
- 生成数据结构校验：SFT 640、DPO 640、SFT validation 64、DPO validation 64、final test 160。
- LLaMA-Factory editable 导入：`0.9.6.dev0`。
- 本地 CUDA：PyTorch `2.5.1+cu121`，1 张 RTX 3060 6GB；本地未安装 DeepSpeed/vLLM，不能代替 AutoDL 双卡测试。
