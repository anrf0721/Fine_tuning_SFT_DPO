#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地版 SFT 模型评估（evalscope 1.x 官方框架 + transformers 本地推理后端）。

技术栈：
- evalscope：评测框架（TaskConfig / ModelAPI / DataAdapter / run_task / Score）
- transformers + peft：本地 HF 推理后端（3060 6G 可跑，代替云端 vLLM）
- 7 维业务质检：required_facts / required_questions / required_actions /
  prohibited_actions(违禁拦截) / 人设合规 / 分点格式 / 回答完整度

用法（项目根目录，项目虚拟环境）：
    python scripts/eval_sft_local.py --limit 5     # 抽 5 条调试
    python scripts/eval_sft_local.py               # 全量 1000 条验证集
    python scripts/eval_sft_local.py --no-adapter  # 只评测基座（不挂 LoRA）

输出：
    data/processed/sft_eval_report.json    汇总报告（合格率、7 维度、场景得分分布）
    data/processed/sft_bad_cases.jsonl     未通过质检样本（里程碑四 DPO rejected 池）
    data/processed/evalscope_output/       evalscope 官方评测产物（含 JSON/HTML 报告）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from jsonschema import Draft202012Validator
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------- evalscope 官方 API ----------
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
from evalscope.api.tool import ToolInfo, ToolParams

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL_PATH = "E:/尚硅谷/software/model_qwen3_06B"
LORA_PATH = ROOT / "finetuned/sft_local_3060"
DATA_PATH = ROOT / "data/processed/sft_validation.jsonl"
SEED_DIR = ROOT / "data/v2/seeds/validation"
SCHEMA_PATH = ROOT / "data/v2/tool_schemas.json"
EVAL_DATA = ROOT / "data/processed/evalscope_xiaopeng.jsonl"
REPORT_PATH = ROOT / "data/processed/sft_eval_report.json"
BAD_PATH = ROOT / "data/processed/sft_bad_cases.jsonl"
WORK_DIR = ROOT / "data/processed/evalscope_output"

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

GEN_KWARGS = {"temperature": 0.7, "top_p": 0.8, "max_new_tokens": 512, "do_sample": True}

FABRICATED_PHRASES = (
    "已经为您确认", "已为您确认", "系统查询显示", "查询结果显示", "系统直接判定",
    "保证预约成功", "一定有名额", "免费更换", "马上赔偿", "费用由我们承担",
)

# 每条样本的逐条打分结果（match_score 中收集，run_task 后汇总落盘）
PER_SAMPLE: List[Dict[str, Any]] = []


# ====================== 工具调用解析与校验 ======================
def load_tool_map() -> Dict[str, Dict[str, Any]]:
    tools = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))["tools"]
    return {t["name"]: t for t in tools}


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """从模型输出中解析 <tool_call> JSON 块（Qwen3 工具调用格式）。"""
    out: List[Dict[str, Any]] = []
    for block in TOOL_CALL_RE.findall(text):
        block = block.strip()
        if block.startswith("```"):
            block = re.sub(r"^```(?:json)?\s*|\s*```$", "", block).strip()
        try:
            payload = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or not payload.get("name"):
            continue
        arguments = payload.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = None
        out.append({"name": str(payload["name"]), "arguments": arguments})
    return out


def validate_args(schema: Dict[str, Any], arguments: Any) -> tuple[bool, str]:
    if not isinstance(arguments, dict):
        return False, "arguments 不是 JSON 对象"
    try:
        Draft202012Validator(schema.get("parameters", {})).validate(arguments)
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, (str(e).splitlines()[0] if str(e) else "参数校验失败")


# ====================== 7 维业务规则引擎 ======================
def score_rules(rules: Dict[str, Any], response: str) -> tuple[int, List[str]]:
    """按 7 大质检维度打分，返回 (得分 0-7, 扣分原因列表)。"""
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


# ====================== evalscope 自定义模型后端 ======================
class HFModelAPI(ModelAPI):
    """本地 transformers + LoRA 推理后端，实现 evalscope ModelAPI 官方接口。"""

    def __init__(self, model_name: str, base_url: str | None = None,
                 api_key: str | None = None, config: GenerateConfig = GenerateConfig(), **kwargs):
        super().__init__(model_name, base_url, api_key, config, **kwargs)
        model_path = kwargs.get("model_path") or model_name
        adapter_path = kwargs.get("adapter_path")

        print(f"加载基座模型: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        if adapter_path:
            print(f"挂载 LoRA: {adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, adapter_path, is_trainable=False)
        self.model.eval()

    def generate(self, input, tools=None, tool_choice: str = "auto",
                 config: GenerateConfig | None = None) -> ModelOutput:
        messages = [{"role": m.role, "content": m.content} for m in input]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        cfg = (config or self.config).model_dump(exclude_none=True)
        gen_kwargs = dict(GEN_KWARGS)
        if cfg.get("max_tokens"):
            gen_kwargs["max_new_tokens"] = cfg["max_tokens"]
        if cfg.get("temperature") is not None:
            gen_kwargs["temperature"] = cfg["temperature"]
        if cfg.get("top_p") is not None:
            gen_kwargs["top_p"] = cfg["top_p"]

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        text = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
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
    """基于 GeneralQAAdapter：输入为 system+user 消息，参考答案为规则 JSON，打分走 7 维业务规则。"""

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

        user_input = ""
        msgs = task_state.input if isinstance(getattr(task_state, "input", None), list) else []
        for msg in msgs:
            if getattr(msg, "role", "") == "user":
                user_input = msg.content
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

        return Score(
            value={"business_rules": float(score)},
            main_score_name="business_rules",
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            metadata={"passed": passed, "reasons": reasons},
        )


# ====================== 数据准备 ======================
def build_eval_records(records: List[Dict], seed_map: Dict) -> List[Dict]:
    """把验证集转成 evalscope 数据集：messages=system+user，rules=业务约束 JSON。"""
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
        }
        out.append({"messages": chat, "rules": rules})
    if skipped:
        print(f"[警告] {skipped} 条找不到原始种子，已跳过", file=sys.stderr)
    return out


def write_report(limit: int) -> None:
    """基于 PER_SAMPLE 生成汇总报告与坏例文件。"""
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
        "adapter": str(LORA_PATH),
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

    print("\n=== 评估完成（evalscope） ===")
    print(f"合格率: {report['qualified_rate']:.1%} ({passed_n}/{total})")
    print(f"坏例: {report['bad_cases_count']} 条 -> {BAD_PATH}")
    print(f"报告: {REPORT_PATH}")
    print(f"evalscope 产物: {WORK_DIR}")


# ====================== 主流程 ======================
def main() -> int:
    parser = argparse.ArgumentParser(description="本地 SFT 模型评估（evalscope + 本地 HF）")
    parser.add_argument("--model", default=BASE_MODEL_PATH, help="本地基座模型路径")
    parser.add_argument("--adapter", default=str(LORA_PATH), help="本地 LoRA adapter 路径")
    parser.add_argument("--no-adapter", action="store_true", help="只评测基座模型，不挂载 LoRA")
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 条（0=全量）")
    parser.add_argument("--offset", type=int, default=0, help="从验证集第 N 条开始评测")
    args = parser.parse_args()

    model_path = Path(args.model).expanduser()
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"本地模型目录不存在或缺少 config.json: {model_path}")
    adapter_path = Path(args.adapter).expanduser()
    if not args.no_adapter and not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"LoRA 目录不存在: {adapter_path}（如只评测基座请加 --no-adapter）")

    records = load_jsonl(DATA_PATH)
    records = records[max(0, args.offset):]
    if args.limit > 0:
        records = records[:args.limit]
    seed_map = load_seed_map()
    eval_records = build_eval_records(records, seed_map)
    print(f"验证集: {len(eval_records)} 条 | 模型: {model_path}")

    EVAL_DATA.parent.mkdir(parents=True, exist_ok=True)
    EVAL_DATA.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_records), encoding="utf-8"
    )

    # evalscope TaskConfig：model 传自定义 ModelAPI 实例（官方支持的接入方式）
    # 注意 model_name 必须用短标识：evalscope 缓存/报告路径会拼接 model_name，
    # 绝对路径会导致 os.path.join 把缓存目录顶替成模型目录。
    task_cfg = TaskConfig(
        model=HFModelAPI(
            model_name="xiaopeng_hf_local",
            model_path=str(model_path),
            adapter_path=str(adapter_path) if not args.no_adapter else None,
        ),
        model_id="xiaopeng_hf_local",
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
