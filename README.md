# 小鹏官方智能客服「小P」训练、评测与本地部署流水线

面向汽车售后 8 类场景，用 **SFT + DPO** 把通用大模型对齐成官方客服「小P」。全程双轨：

| 轨道 | 目的 | 硬件 | 基座 | 训练量 |
| --- | --- | --- | --- | --- |
| 本地冒烟 | 打通代码、显存、工具调用、前后端 | Windows + RTX 3060 6G | `E:/尚硅谷/software/model_qwen3_06B`（Qwen3-0.6B） | SFT 30 step / DPO 60 step，4bit QLoRA |
| 云端生产 | 产出可验收权重 | AutoDL 双卡 32G×2 | `/root/autodl-tmp/Qwen2.5-7B-Instruct` | SFT 3 epoch / DPO，ZeRO-2 LoRA |

人设：小鹏汽车官方 AI 智能客服顾问「小P」；服务对象称「鹏友」。回答必须满足 7 维质检：小P / 鹏友 / 温馨提示、分点解答、`required_facts`、`required_questions`、`required_actions`、禁止 `prohibited_actions`、完整度。

`data/v2/seeds/final_test/` **只允许里程碑六使用**，禁止混入训练、调参、Bad Case 采集。

---

## 1. 实际使用顺序（先看这个）

依赖关系是单向的，**不要跳步**。本地和云端脚本成对存在，选一条轨道走到底。

```text
环境准备
  └─ M1 构造 SFT 数据          scripts/build_dataset.py
       └─ M2 训练 SFT          run_sft_local.py  或  run_sft_cloud.py
            ├─ 可选：工具调用抽检  scripts/check_tool_calls.py
            └─ M3 评估 SFT     eval_sft_local.py 或 eval_sft_cloud.py
                 └─ M4 构造 DPO 偏好对
                      build_dpo_dataset_local.py 或 build_dpo_dataset_cloud.py
                      └─ 可选：DPO 质量报告  scripts/report_dpo_quality.py
                           └─ M5 训练 DPO   run_dpo_local.py 或 run_dpo_cloud.py
                                └─ M6 竞技场终评
                                     eval_dpo_local.py 或 eval_dpo_cloud.py
                                     └─ 本地演示（仅本地轨）
                                          终端1: scripts/serve_dpo_local.py
                                          终端2: scripts/serve_web.py
                                          可选:  scripts/bench_dpo_local.py
```

### 1.1 本地轨完整命令

```powershell
cd "C:\python file\kb_0515\customer_service_agent"
uv sync --extra local

# M1 构造 SFT：train 9000 / val 1000
python scripts/build_dataset.py

# M2 本地 30-step QLoRA → finetuned/sft_local_3060
python scripts/run_sft_local.py

# 可选：验证集上抽检 tool_required 样本是否真发 <tool_call>
python scripts/check_tool_calls.py --limit 5

# M3 EvalScope 7 维评测，沉淀 Bad Case（先 --limit 冒烟再全量）
python scripts/eval_sft_local.py --limit 5
python scripts/eval_sft_local.py

# M4 用 SFT 模型多次采样，按业务分差选 chosen/rejected
python scripts/build_dpo_dataset_local.py --limit 10 --samples-per-prompt 4
python scripts/build_dpo_dataset_local.py
python scripts/report_dpo_quality.py

# M5 本地 60-step DPO（必须已有 finetuned/sft_local_3060）
python scripts/run_dpo_local.py

# M6 同一套 final_test：SFT vs DPO
python scripts/eval_dpo_local.py --limit 2
python scripts/eval_dpo_local.py

# 本地对话演示（两个终端）
python scripts/serve_dpo_local.py          # API http://127.0.0.1:7860
python scripts/serve_web.py                # 页面 http://127.0.0.1:5500

# 可选：对已启动的 API 做分档压测
python scripts/bench_dpo_local.py --requests 8 --max-concurrency 4
```

本地目标是链路、显存和坏例特征，**不要求合格率 80%**。

### 1.2 云端轨完整命令

把项目放到 `/root/autodl-tmp/customer_service_agent`，基座放到 `/root/autodl-tmp/Qwen2.5-7B-Instruct`。评测默认 `--backend hf`（`device_map=auto`），只有驱动足够新才用 `--backend vllm`。Windows 不要装 DeepSpeed / vLLM。

```bash
cd /root/autodl-tmp/customer_service_agent

python scripts/build_dataset.py

python scripts/run_sft_cloud.py

CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_sft_cloud.py --backend hf --limit 5
CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_sft_cloud.py --backend hf

CUDA_VISIBLE_DEVICES=0,1 python scripts/build_dpo_dataset_cloud.py --target-pairs 10000
python scripts/report_dpo_quality.py

python scripts/run_dpo_cloud.py

CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_dpo_cloud.py --backend hf --limit 5
CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_dpo_cloud.py --backend hf
```

云端目标：业务合格率 ≥ 80%，并给出 SFT vs DPO Win Rate 报告。

---

## 2. 仓库结构

```text
customer_service_agent/
├── configs/                         # LLaMA-Factory 训练 YAML，本地/云端严格拆分
│   ├── sft_lora_local_3060.yaml     # 0.6B 4bit，max_steps=30
│   ├── sft_lora_cloud_zero2.yaml    # 7B ZeRO-2，3 epoch
│   ├── dpo_lora_local_3060.yaml     # 60-step，接 sft_local_3060
│   └── dpo_lora_cloud_zero2.yaml
├── data/
│   ├── v2/seeds/train|validation|final_test/   # 8 类业务种子 JSONL
│   ├── v2/tool_schemas.json         # 工具 JSON Schema 注册表
│   ├── v2/seed.schema.json
│   ├── dataset_info.json            # LLaMA-Factory 数据集注册
│   └── processed/                   # 脚本产出（训练/评测/报告）
├── finetuned/                       # LoRA 权重（Git 忽略）
│   ├── sft_local_3060 / sft_cloud_zero2
│   └── dpo_local_3060 / dpo_cloud_zero2
├── scripts/                         # 六里程碑 + 运行时 + 本地服务
├── web/                             # 静态聊天页（与 API 分离）
│   ├── index.html / app.js / style.css
├── docs/                            # 架构设计文档
├── LLaMA-Factory/                   # 训练框架源码（由 run_* 调用）
└── pyproject.toml
```

---

## 3. 环境

**本地（Windows / RTX 3060 6G）**

```powershell
cd "C:\python file\kb_0515\customer_service_agent"
uv sync --extra local
```

- 基座默认 `E:/尚硅谷/software/model_qwen3_06B`
- PyTorch `2.5.1+cu121`
- 不要在 Windows 装 DeepSpeed / vLLM

**云端（AutoDL：PyTorch 2.5.1 / Python 3.12 / CUDA 12.4 / 双卡 32G）**

镜像自带 PyTorch；按需安装 `evalscope` / `peft`。不要和本地 extra 混合同步。

依赖边界：

- 默认 `uv sync`：数据处理（jsonschema、pyyaml）
- `uv sync --extra local`：Windows 训练 + 评测 + FastAPI 服务
- 云端评测栈走镜像 PyTorch；vLLM 仅在驱动允许时用 `--backend vllm`

---

## 4. 数据与配置模块

### `data/v2/seeds/`

业务种子，按 8 类场景分文件（用户特征、服务政策、故障分诊、预约进店、维修交付、救援保险、投诉、客户运营）。每条含 `scenario`、`user_goal`、`required_facts/questions/actions`、`prohibited_actions`、`tool_required` 等。

- `train/`：扩写成 SFT 训练集
- `validation/`：SFT 评测与工具抽检
- `final_test/`：仅 M6 竞技场

### `data/v2/tool_schemas.json`

全部客服工具的 JSON Schema（如 `vehicle_feature_query`、`service_booking`、`complaint_case_create`）。训练时写入样本 `tools` 列；推理时注入 chat template；部署时由 `local_tools.execute()` 按名字分发。

### `data/dataset_info.json`

给 LLaMA-Factory 注册：

- `car_sft_demo` → `processed/sft_train.jsonl`（ShareGPT）
- `car_dpo_train` / `car_dpo_validation` → DPO pairwise

`build_dataset.py` / DPO 构造脚本会自动合并写入，一般不用手改。

### `configs/*.yaml`

训练超参，由 `run_*` 原样交给 `llamafactory.cli train`：

| 文件 | stage | 基座 | Adapter 起点 | 关键超参 | 产出 |
| --- | --- | --- | --- | --- | --- |
| `sft_lora_local_3060.yaml` | sft | 本地 0.6B | 无 | 4bit，batch=1，acc=8，30 step | `finetuned/sft_local_3060` |
| `sft_lora_cloud_zero2.yaml` | sft | 云端 7B | 无 | ZeRO-2，3 epoch | `finetuned/sft_cloud_zero2` |
| `dpo_lora_local_3060.yaml` | dpo | 本地 0.6B | `sft_local_3060` | pref_beta=0.1，60 step | `finetuned/dpo_local_3060` |
| `dpo_lora_cloud_zero2.yaml` | dpo | 云端 7B | `sft_cloud_zero2` | ZeRO-2 DPO | `finetuned/dpo_cloud_zero2` |

---

## 5. 公共运行时（被多处 import，无独立 CLI）

### `scripts/tool_runtime.py`

工具调用运行时，贯穿 M1 / M3 / M4 / M6 / 本地服务。

- 读 `tool_schemas.json`，生成 LLaMA-Factory 需要的 `tools` 列
- `render_chat()`：用 tokenizer chat template 注入 tools，并关闭 thinking
- `parse_tool_calls()`：从模型输出抽取 `<tool_call>{name, arguments}</tool_call>`
- `fill_tool_args()` / `demo_tool_result()`：训练样本里填参和演示回包（明确标注不是真实门店结果）
- 提供统一人设 `SYS_PROMPT`

### `scripts/local_tools.py`

**部署用真实执行器**（内存演示库，不是评测金标）。`execute(name, arguments)` 按 schema 工具名分发，返回结构化 JSON 写回 observation。未知工具返回 error，不编造成功。

### `scripts/safety_guard.py`

违禁 / 虚构检测：抓「声称已经查到 / 已经办成」等行为模式，而不是穷举城市门店词表。供评测与 DPO 打分使用。

---

## 6. 六里程碑脚本

### M1 `scripts/build_dataset.py` — 构造 SFT 数据

**做什么：** 读 `seeds/train` 与 `seeds/validation`，用车型 / 城市 / 渠道 / 语气等实体池扩写，生成 ShareGPT 对话；`tool_required=true` 时写出 function_call + observation 六步闭环。哈希去重后定额写出。

**用法：**

```powershell
python scripts/build_dataset.py          # full：9000 / 1000
python scripts/build_dataset.py smoke    # 小规模冒烟
```

**产出：**

- `data/processed/sft_train.jsonl`
- `data/processed/sft_validation.jsonl`
- 更新 `data/dataset_info.json`

**前置：** 种子和 `tool_schemas.json` 已在仓库里。
**后置：** 才能跑 M2。

### M2 `scripts/run_sft_local.py` / `run_sft_cloud.py` — 训练 SFT

薄封装：在项目根调用 `python -m llamafactory.cli train <对应 yaml>`。

**前置：** M1 的 jsonl + `dataset_info.json`。
**产出：** `finetuned/sft_local_3060` 或 `finetuned/sft_cloud_zero2`（adapter、trainer_log、TensorBoard）。

### 可选 `scripts/check_tool_calls.py` — 工具调用抽检

加载基座 + SFT LoRA，只抽 `tool_required=true` 的验证样本，检查是否发出合法 `<tool_call>`。

```powershell
python scripts/check_tool_calls.py --limit 5
python scripts/check_tool_calls.py --seed <seed_id>
```

产出 `data/processed/tool_call_check.jsonl`。建议在 M2 之后、M3 之前跑。

### M3 `scripts/eval_sft_local.py` / `eval_sft_cloud.py` — 评估 SFT

加载 SFT Adapter，在 **validation 种子** 上批量生成，按 7 维规则 + 安全检测打分，用 EvalScope 出 HTML。

```powershell
python scripts/eval_sft_local.py --limit 5     # 冒烟
python scripts/eval_sft_local.py               # 全量
python scripts/eval_sft_local.py --self-test   # 不加载模型，只验收规则
```

云端加 `--backend hf|vllm`。

**产出：**

- `data/processed/sft_eval_report.json`
- `data/processed/sft_bad_cases.jsonl`（M4 优先题源）
- `data/processed/evalscope_output/reports/report.html`

**前置：** M2 权重。训练集禁止拿来评测。

### M4 `scripts/build_dpo_dataset_local.py` / `build_dpo_dataset_cloud.py` — 构造 DPO

用 **SFT 模型** 对同一问题多次随机采样，业务分与文风分分开，`pair_allowed()` 要求业务分差足够，拦截「只因更长而获胜」。题源默认 `mixed`：优先 Bad Case，再用 SFT 训练问题补齐。按问题切 10% 验证集，同一问题不跨集合。

```powershell
python scripts/build_dpo_dataset_local.py --self-test
python scripts/build_dpo_dataset_local.py --limit 10 --samples-per-prompt 4
python scripts/build_dpo_dataset_local.py --source mixed --target-pairs 10000
```

云端可加 `--backend hf|vllm`。

**产出：** `dpo_train.jsonl`、`dpo_validation.jsonl`、`dpo_samples.jsonl`。

### 可选 `scripts/report_dpo_quality.py` — DPO 数据质检

重打分、长度偏见、Bad Case 占比、抽查可分性，生成对照卡片。

```powershell
python scripts/report_dpo_quality.py
```

产出 `dpo_quality_report.html` / `dpo_quality_report.json`。建议 M4 后、M5 前看一眼。

### M5 `scripts/run_dpo_local.py` / `run_dpo_cloud.py` — 训练 DPO

同样调用 LLaMA-Factory，YAML 里 `adapter_name_or_path` 指向对应 SFT Adapter，`pref_loss=sigmoid`。

**前置：** M2 权重 + M4 jsonl。
**产出：** `finetuned/dpo_local_3060` 或 `finetuned/dpo_cloud_zero2`。

### M6 `scripts/eval_dpo_local.py` / `eval_dpo_cloud.py` — 竞技场终评

**只用 `seeds/final_test`**。先后加载 SFT / DPO，同一题对战，汇总 Win Rate，沉淀 Good/Bad Case。

```powershell
python scripts/eval_dpo_local.py --limit 2
python scripts/eval_dpo_local.py
python scripts/eval_dpo_local.py --bench   # 竞技场后再压测已启动的 FastAPI
```

**产出：**

- `data/processed/evalscope_arena_local/` 或 `..._cloud/`（含 `arena_report.html`）
- `dpo_vs_sft_local.json` / `dpo_vs_sft_cloud.json`
- `dpo_good_cases_*.jsonl`、`dpo_bad_cases_*.jsonl`、`*_details.jsonl`

---

## 7. 本地服务与压测（M6 之后）

前后端分离：API 加载模型，静态页跨域打 SSE。

### `scripts/serve_dpo_local.py`

FastAPI + CORS + SSE。启动时加载 Qwen3-0.6B + `finetuned/dpo_local_3060`。

- `GET /health`
- `POST /v1/chat/stream` 与 `/chat/stream`

请求体兼容：

```json
{"message": "尾门感应不开，帮我查功能并预约到店", "history": []}
```

也接受 OpenAI 风格 `{"messages":[{"role":"user","content":"..."}]}`。

SSE 事件：`token` / `tool` / `done` / `error`。模型输出 `<tool_call>` 时由 `local_tools.execute()` **真执行**，再把 observation 续写进对话（最多两轮工具）。

```powershell
python scripts/serve_dpo_local.py
python scripts/serve_dpo_local.py --port 7860 --max-new-tokens 384
```

默认 `http://127.0.0.1:7860`。改过脚本后必须重启该进程。

### `scripts/serve_web.py`

只托管 `web/`，默认 `http://127.0.0.1:5500`。页面里 API 地址填 `http://127.0.0.1:7860`。

### `web/index.html` + `web/app.js` + `web/style.css`

聊天 UI：`fetch` POST JSON，解析 SSE，把 token 拼到气泡，工具调用显示在下方 trace。

### `scripts/bench_dpo_local.py`

对 **已经启动** 的 API 分档并发压测（1,2,4,...），统计 tok/s、TTFT、P95/P99，对照 SLA。

```powershell
python scripts/bench_dpo_local.py --requests 8 --max-concurrency 4
```

产出 `data/processed/dpo_bench_local.json`。也可由 `eval_dpo_local.py --bench` 在竞技场结束后自动调用。

---

## 8. 关键产出一览

| 阶段 | 文件 |
| --- | --- |
| M1 | `data/processed/sft_train.jsonl`、`sft_validation.jsonl` |
| M2 | `finetuned/sft_local_3060` 或 `finetuned/sft_cloud_zero2` |
| 工具抽检 | `data/processed/tool_call_check.jsonl` |
| M3 | `sft_eval_report.json`、`sft_bad_cases.jsonl`、`evalscope_output/reports/report.html` |
| M4 | `dpo_train.jsonl`、`dpo_validation.jsonl`、`dpo_samples.jsonl` |
| 质检 | `dpo_quality_report.html`、`dpo_quality_report.json` |
| M5 | `finetuned/dpo_local_3060` 或 `finetuned/dpo_cloud_zero2` |
| M6 | `evalscope_arena_*/arena_report.html`、`dpo_vs_sft_*.json` |
| 压测 | `dpo_bench_local.json` |

---

## 9. 常见卡点

1. **跳过 M1 直接训练**：LLaMA-Factory 找不到 `car_sft_demo` 或 jsonl。
2. **跳过 M2 做 DPO**：YAML 的 `adapter_name_or_path` 指向空目录。
3. **M4 没有 Bad Case**：先跑完 M3，或 `--source train`（质量会差一些）。
4. **M6 用了 train/validation**：污染终评，必须用 `final_test`。
5. **本地服务 422**：请求必须是 JSON body `{"message","history"}`；改过 `serve_dpo_local.py` 后要重启 API 进程。
6. **页面能打开但不回复**：确认两个进程都在，且页面 API 为 `http://127.0.0.1:7860`。
7. **云端 vLLM 起不来**：改 `--backend hf`。
8. **Windows 装 DeepSpeed**：不要装，本地 yaml 已禁用。

更细的验收条文见 `docs/architecture_design.md`、`docs/architecture_design_data.md`。
