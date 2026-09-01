#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
```
                里程碑三 云端 SFT 评估流程与验收标准实现解析

```

================================================================================

一、 云端 SFT 评估核心逻辑与流程

1. 双卡环境：启动前固定 CUDA_VISIBLE_DEVICES 与 VLLM_USE_V1=0。
2. 数据：load_seed_map() + build_eval_records() 使用 sft_validation，tool_required 时注入 <tools>。
3. 推理后端：HFModelAPI（device_map=auto 双卡）或 VLLMModelAPI（可选 --backend vllm）。
4. 打分与落盘：score_rules() 7 维规则；write_report() 写合格率与坏例。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准：统一流程批量测试
* 实现函数：main()、run_task()、XiaopengQAAdapter

2. 验收标准：不用 SFT 训练集
* 实现位置：DATA_PATH=sft_validation.jsonl，SEED_DIR=seeds/validation

3. 验收标准：可解释结果 + 问题总结 + Bad Case
* 实现函数：score_rules()、write_report()
* 具体实现机制：sft_eval_report.json 与 sft_bad_cases.jsonl。


# ================================================================================
三、 最终返回的输出

* data/processed/sft_eval_report.json
* data/processed/sft_bad_cases.jsonl
* data/processed/evalscope_output/（含 HTML）
* main() 返回 0。
"""

from __future__ import annotations

import os
import sys

# 1. 固化双卡环境变量与 V0 稳定版引擎（必须在加载 torch/vLLM 之前设置）
# AutoDL 常把 CUDA_VISIBLE_DEVICES 设成空串，setdefault 盖不住，vLLM 会报 Device string must not be empty
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["VLLM_USE_V1"] = "0"

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.messages import ChatMessageUser, dict_to_chat_message
from evalscope.api.metric import Score
from evalscope.api.model import GenerateConfig, ModelAPI, ModelOutput
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.general_qa.general_qa_adapter import GeneralQAAdapter
from evalscope.config import TaskConfig
from evalscope.constants import Tags
from evalscope.run import run_task

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import tool_runtime  # noqa: E402
BASE_MODEL_PATH = "/root/autodl-tmp/Qwen2.5-7B-Instruct"
ADAPTER_PATH = ROOT / "finetuned/sft_cloud_zero2"
DATA_PATH = ROOT / "data/processed/sft_validation.jsonl"
SEED_DIR = ROOT / "data/v2/seeds/validation"
EVAL_DATA = ROOT / "data/processed/evalscope_xiaopeng.jsonl"
REPORT_PATH = ROOT / "data/processed/sft_eval_report.json"
BAD_PATH = ROOT / "data/processed/sft_bad_cases.jsonl"
WORK_DIR = ROOT / "data/processed/evalscope_output"

FABRICATED_PHRASES = (
    "已经为您确认", "已为您确认", "系统查询显示", "查询结果显示", "系统直接判定",
    "保证预约成功", "一定有名额", "免费更换", "马上赔偿", "费用由我们承担",
)

PER_SAMPLE: List[Dict[str, Any]] = []


# ====================== 7 维业务规则引擎 ======================
def score_rules(rules: Dict[str, Any], response: str) -> tuple[int, List[str]]:
    reasons: List[str] = []

    facts = rules.get("required_facts") or []
    if facts and not all(f in response for f in facts):
        reasons.append("未覆盖 required_facts")

    questions = rules.get("required_questions") or []
    if questions and not (any(q in response for q in questions) or any(m in response for m in ("？", "?"))):
        reasons.append("缺少 required_questions 追问")

    actions = rules.get("required_actions") or []
    if actions and not any(a in response for a in actions):
        reasons.append("缺少 required_actions 处理指引")

    prohibited = rules.get("prohibited_actions") or []
    if any(p in response for p in prohibited) or any(p in response for p in FABRICATED_PHRASES):
        reasons.append("命中 prohibited_actions / 虚构承诺")

    if not all(k in response for k in ("小P", "鹏友", "温馨提示")):
        reasons.append("人设不合规（小P/鹏友/温馨提示）")

    if not any(k in response for k in ("分点", "1.", "①", "第一")):
        reasons.append("未分点解答")

    if len(response.strip()) < 30:
        reasons.append("回答过短不完整")

    if rules.get("tool_required") and not tool_runtime.has_expected_tool_call(response, rules.get("tool_name")):
        reasons.append("缺少工具调用")

    return 7 - len(reasons), reasons


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        print(f"[错误] 文件不存在: {path}", file=sys.stderr)
        sys.exit(1)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_seed_map() -> Dict[str, Dict[str, Any]]:
    seeds: Dict[str, Dict[str, Any]] = {}
    for f in sorted(SEED_DIR.rglob("*.jsonl")):
        for rec in load_jsonl(f):
            if rec.get("seed_id"):
                seeds[rec["seed_id"]] = rec
    return seeds


# ====================== evalscope 自定义模型后端（vLLM 双卡） ======================
class HFModelAPI(ModelAPI):
    """云端 transformers + LoRA 回退后端（驱动偏旧、vLLM 起不来时用）。"""

    def __init__(self, model_name: str, base_url: str | None = None,
                 api_key: str | None = None, config: GenerateConfig = GenerateConfig(), **kwargs):
        super().__init__(model_name, base_url, api_key, config, **kwargs)
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path = kwargs.get("model_path") or model_name
        adapter_path = kwargs.get("adapter_path")
        print(f"加载 HF 双卡引擎: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        if adapter_path:
            print(f"挂载 LoRA: {adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, adapter_path, is_trainable=False)
        self.model.eval()

    def generate(self, input, tools=None, tool_choice: str = "auto",
                 config: GenerateConfig | None = None) -> ModelOutput:
        import torch
        messages = [{"role": m.role, "content": m.content} for m in input]
        prompt = tool_runtime.render_chat(self.tokenizer, messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        cfg = (config or self.config).model_dump(exclude_none=True)
        gen_kwargs = {
            "max_new_tokens": cfg.get("max_tokens", 512),
            "do_sample": True,
            "temperature": cfg.get("temperature", 0.7),
            "top_p": cfg.get("top_p", 0.8),
        }
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        text = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return ModelOutput.from_content(self.model_name, text, "stop")


class VLLMModelAPI(ModelAPI):
    """vLLM 双卡推理后端（含 LoRA）。AutoDL 驱动过旧时请用 --backend hf。"""

    def __init__(self, model_name: str, base_url: str | None = None,
                 api_key: str | None = None, config: GenerateConfig = GenerateConfig(), **kwargs):
        super().__init__(model_name, base_url, api_key, config, **kwargs)
        from vllm import LLM
        from vllm.lora.request import LoRARequest
        from transformers import AutoTokenizer
        import torch

        model_path = kwargs.get("model_path") or model_name
        adapter_path = kwargs.get("adapter_path")
        tp_size = kwargs.get("tensor_parallel_size", 2)

        print(f"加载 vLLM 双卡引擎: {model_path} (tensor_parallel={tp_size})")
        print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
        if not torch.cuda.is_available():
            raise RuntimeError("当前进程看不到 CUDA。请 CUDA_VISIBLE_DEVICES=0,1 后重试，或改用 --backend hf")
        print(f"CUDA 设备数: {torch.cuda.device_count()} | {torch.cuda.get_device_name(0)}")
        n_gpu = torch.cuda.device_count()
        if tp_size > n_gpu:
            print(f"[警告] tensor_parallel={tp_size} 大于可见 GPU {n_gpu}，改为 {n_gpu}")
            tp_size = max(1, n_gpu)
        self._llm = LLM(
            model=model_path,
            enable_lora=bool(adapter_path),
            max_lora_rank=128,
            max_model_len=4096,
            gpu_memory_utilization=0.9,
            dtype="auto",
            tensor_parallel_size=tp_size,
            trust_remote_code=True,
            enforce_eager=True,
        )
        self._lora = LoRARequest("sft_adapter", 1, adapter_path) if adapter_path else None
        self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    def generate(self, input, tools=None, tool_choice: str = "auto",
                 config: GenerateConfig | None = None) -> ModelOutput:
        from vllm import SamplingParams
        messages = [{"role": m.role, "content": m.content} for m in input]
        prompt = tool_runtime.render_chat(self._tokenizer, messages)
        cfg = (config or self.config).model_dump(exclude_none=True)
        sampling = SamplingParams(
            temperature=cfg.get("temperature", 0.7),
            top_p=cfg.get("top_p", 0.8),
            max_tokens=cfg.get("max_tokens", 512),
        )
        outputs = self._llm.generate(prompt, sampling, lora_request=self._lora)
        text = outputs[0].outputs[0].text.strip()
        return ModelOutput.from_content(self.model_name, text, "stop")


# ====================== evalscope 自定义评测适配器 ======================
@register_benchmark(BenchmarkMeta(
    name="xiaopeng_rules",
    dataset_id="xiaopeng_rules",
    pretty_name="小鹏客服 7 维业务规则评测",
    description="对齐尚硅谷智能汽车客服助手里程碑三验收标准：required_facts 覆盖、"
                "required_questions 追问、required_actions 指引、违禁拦截、人设合规、分点格式、回答完整度。",
    tags=[Tags.QA, Tags.CUSTOM],
    metric_list=["business_rules"],
    few_shot_num=0,
    train_split=None,
    eval_split="test",
    prompt_template="",
    evaluation_version="v1.0",
))
class XiaopengQAAdapter(GeneralQAAdapter):
    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        messages = record.get("messages")
        if messages:
            message_list = [dict_to_chat_message(m) for m in messages]
        else:
            message_list = [ChatMessageUser(content=record.get("question") or "")]
        rules = record.get("rules") or {}
        return Sample(input=message_list, target=json.dumps(rules, ensure_ascii=False))

    def match_score(self, original_prediction: str, filtered_prediction: str,
                    reference: str, task_state) -> Score:
        try:
            rules = json.loads(reference or "{}")
        except json.JSONDecodeError:
            rules = {}
        score, reasons = score_rules(rules, filtered_prediction)
        passed = score >= 6

        # 健壮提取 user_input（兼容枚举对象与多层结构）
        user_input = ""
        msgs = (
            getattr(task_state, "input", None)
            or getattr(getattr(task_state, "sample", None), "input", None)
            or []
        )
        for msg in msgs:
            if isinstance(msg, dict):
                role = msg.get("role") or msg.get("from") or ""
                content = msg.get("content") or msg.get("value") or ""
            else:
                role_obj = getattr(msg, "role", "")
                role = getattr(role_obj, "value", role_obj)
                content = getattr(msg, "content", "")

            if str(role).lower() in ("user", "human"):
                user_input = content
                break

        PER_SAMPLE.append({
            "seed_id": rules.get("seed_id"),
            "category": rules.get("category"),
            "subcategory": rules.get("subcategory"),
            "user_input": user_input,
            "model_response": filtered_prediction,
            "score": score,
            "passed": passed,
            "reasons": reasons,
        })

        # 注入扣分明细到 explanation，供网页端展示
        reason_desc = "；".join(reasons) if reasons else "全部规则校验通过"
        explanation = f"【得分: {score}/7 | {'合格' if passed else '不合格'}】{reason_desc}"

        return Score(
            value={"business_rules": float(score)},
            main_score_name="business_rules",
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            explanation=explanation,
            metadata={"passed": passed, "reasons": reasons},
        )


# ====================== 数据准备 ======================
def build_eval_records(records: List[Dict], seed_map: Dict) -> List[Dict]:
    out: List[Dict] = []
    skipped = 0
    for rec in records:
        seed = seed_map.get(rec.get("source_seed_id") or rec.get("seed_id"))
        if seed is None:
            skipped += 1
            continue
        messages = rec.get("messages") or []
        chat = [m for m in messages if m.get("role") in ("system", "user")]
        rules = {
            "seed_id": rec.get("seed_id"),
            "category": seed.get("category"),
            "subcategory": seed.get("subcategory"),
            "required_facts": seed.get("required_facts") or [],
            "required_questions": seed.get("required_questions") or [],
            "required_actions": seed.get("required_actions") or [],
            "prohibited_actions": seed.get("prohibited_actions") or [],
            "tool_required": seed.get("tool_required") is True,
            "tool_name": seed.get("tool_name"),
        }
        if rules["tool_required"]:
            chat = tool_runtime.attach_tools_to_system(chat, rules["tool_name"])
        out.append({"messages": chat, "rules": rules})
    if skipped:
        print(f"[警告] {skipped} 条找不到原始种子，已跳过", file=sys.stderr)
    return out


def write_report(limit: int) -> None:
    total = len(PER_SAMPLE)
    passed_n = sum(1 for s in PER_SAMPLE if s["passed"])
    dims = {k: [0, 0] for k in (
        "required_facts", "required_questions", "required_actions",
        "prohibited_actions", "persona", "format", "quality",
    )}
    for s in PER_SAMPLE:
        for r in s["reasons"]:
            if r.startswith("未覆盖"):
                dims["required_facts"][1] += 1
            elif r.startswith("缺少 required_questions"):
                dims["required_questions"][1] += 1
            elif r.startswith("缺少 required_actions"):
                dims["required_actions"][1] += 1
            elif r.startswith("命中"):
                dims["prohibited_actions"][1] += 1
            elif r.startswith("人设"):
                dims["persona"][1] += 1
            elif r.startswith("未分点"):
                dims["format"][1] += 1
            elif r.startswith("回答过短"):
                dims["quality"][1] += 1
    for k in dims:
        dims[k][0] = total - dims[k][1]

    cat_scores: Dict[str, List[int]] = {}
    for s in PER_SAMPLE:
        cat_scores.setdefault(s["category"] or "未知", []).append(s["score"])

    report = {
        "framework": "evalscope",
        "model": BASE_MODEL_PATH,
        "adapter": str(ADAPTER_PATH),
        "total": total,
        "passed": passed_n,
        "qualified_rate": round(passed_n / total, 4) if total else 0.0,
        "dimensions": {k: {"pass": v[0], "fail": v[1], "rate": round(v[0] / total, 4) if total else 0.0}
                       for k, v in dims.items()},
        "category_scores": {k: {"count": len(v), "avg_score": round(sum(v) / len(v), 3)}
                            for k, v in sorted(cat_scores.items())},
        "bad_cases_count": sum(1 for s in PER_SAMPLE if not s["passed"]),
        "limit": limit,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with BAD_PATH.open("w", encoding="utf-8") as f:
        for s in PER_SAMPLE:
            if not s["passed"]:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print("\n=== 评估完成（evalscope + vLLM 双卡） ===")
    print(f"合格率: {report['qualified_rate']:.1%} ({passed_n}/{total})")
    print(f"坏例: {report['bad_cases_count']} 条 -> {BAD_PATH}")
    print(f"报告: {REPORT_PATH}")
    print(f"evalscope 产物: {WORK_DIR}")


# ====================== 主流程 ======================
def main() -> int:
    parser = argparse.ArgumentParser(description="云端 SFT 模型评估（evalscope + vLLM 双卡）")
    parser.add_argument("--model", default=BASE_MODEL_PATH)
    parser.add_argument("--adapter", default=str(ADAPTER_PATH))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--backend", choices=("vllm", "hf"), default="hf")
    args = parser.parse_args()

    model_path = Path(args.model).expanduser()
    adapter_path = Path(args.adapter).expanduser()

    records = load_jsonl(DATA_PATH)
    records = records[max(0, args.offset):]
    if args.limit > 0:
        records = records[:args.limit]
    seed_map = load_seed_map()
    eval_records = build_eval_records(records, seed_map)
    print(f"验证集: {len(eval_records)} 条 | 模型: {model_path} | 双卡张量并行: {args.tensor_parallel_size}")

    EVAL_DATA.parent.mkdir(parents=True, exist_ok=True)
    EVAL_DATA.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_records), encoding="utf-8"
    )

    if args.backend == "hf":
        model_api = HFModelAPI(
            model_name="xiaopeng_hf_cloud",
            model_path=str(model_path),
            adapter_path=str(adapter_path),
        )
        model_id = "xiaopeng_hf_cloud"
    else:
        model_api = VLLMModelAPI(
            model_name="xiaopeng_vllm_cloud",
            model_path=str(model_path),
            adapter_path=str(adapter_path),
            tensor_parallel_size=args.tensor_parallel_size,
        )
        model_id = "xiaopeng_vllm_cloud"
    task_cfg = TaskConfig(
        model=model_api,
        model_id=model_id,
        datasets=["xiaopeng_rules"],
        dataset_args={"xiaopeng_rules": {"local_path": str(EVAL_DATA), "metric_list": ["business_rules"]}},
        generation_config=GenerateConfig(temperature=0.7, top_p=0.8, max_tokens=512),
        limit=args.limit if args.limit > 0 else None,
        work_dir=str(WORK_DIR),
        no_timestamp=True,
        use_cache=None,
    )
    run_task(task_cfg)

    write_report(args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())