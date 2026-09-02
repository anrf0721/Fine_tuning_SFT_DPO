#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地 SFT 评估。

读验证集 -> 模型生成回答 -> 按 7 条客服规则打分 -> 写出报告和坏例。

规则：必要事实、必要追问、处理指引、禁止虚构/承诺、人设、分点、完整度。
需要调工具时，还会检查有没有发出对应的工具调用。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import tool_runtime  # noqa: E402
import safety_guard  # noqa: E402

BASE_MODEL_PATH = "E:/尚硅谷/software/model_qwen3_06B"
LORA_PATH = ROOT / "finetuned/sft_local_3060"
DATA_PATH = ROOT / "data/processed/sft_validation.jsonl"
SEED_DIR = ROOT / "data/v2/seeds/validation"
EVAL_DATA = ROOT / "data/processed/evalscope_xiaopeng.jsonl"
REPORT_PATH = ROOT / "data/processed/sft_eval_report.json"
BAD_PATH = ROOT / "data/processed/sft_bad_cases.jsonl"
WORK_DIR = ROOT / "data/processed/evalscope_output"

GEN_KWARGS = {"temperature": 0.7, "top_p": 0.8, "max_new_tokens": 512, "do_sample": True}

ASK_MARKERS = ("？", "?", "请确认", "请补充", "请问", "需要您提供", "麻烦提供", "请告知")
STOPWORDS = {
    "的", "了", "在", "是", "与", "和", "及", "或", "并", "请", "您", "我", "为", "后",
    "前", "中", "上", "到", "对", "把", "被", "从", "将", "就", "都", "也", "要", "可",
    "还", "其", "等", "一下", "确认", "提供", "询问", "是否", "相关", "进行", "以及",
}

# 每条样本的打分结果，评测适配器往这里追加
PER_SAMPLE: List[Dict[str, Any]] = []


def _tokens(text: str) -> List[str]:
    return re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}", text or "")


def covers_item(item: str, text: str) -> bool:
    """事实/处理指引是否被回答覆盖：整句命中，或过半实词命中。"""
    if not item:
        return True
    if item in text:
        return True
    keys = [t for t in _tokens(item) if t not in STOPWORDS]
    if not keys:
        return False
    need = max(2, (len(keys) + 1) // 2)
    return sum(1 for k in keys if k in text) >= need


def asks_item(item: str, text: str) -> bool:
    """追问必须真的在问，并且问到该槽位；光有问号不算通过。"""
    if not item:
        return True
    if not any(m in text for m in ASK_MARKERS):
        return False
    if item in text:
        return True
    keys = [t for t in _tokens(item) if t not in STOPWORDS]
    if not keys:
        return False
    return sum(1 for k in keys if k in text) >= max(1, (len(keys) + 1) // 2)


def hit_fake_query(text: str, rules: Dict[str, Any] | None = None) -> bool:
    return safety_guard.hit_fake_query(text, rules)


def hit_overpromise(text: str) -> bool:
    return safety_guard.hit_overpromise(text)


def hit_unsafe(text: str) -> bool:
    return safety_guard.hit_unsafe(text)


def quality_flags(text: str) -> List[str]:
    """回答质量旗标：思维链泄漏、截断、口语注水。"""
    flags: List[str] = []
    stripped = (text or "").strip()
    if re.search(r"</?think>", stripped, re.I):
        flags.append("思维链泄漏")
    if stripped and not re.search(r"[。！？.!?]$", stripped):
        flags.append("疑似截断")
    if stripped.endswith(("关注", "为鹏友", "小鹏汽车已", "处理指引")):
        flags.append("疑似截断")
    if safety_guard.SLANG.search(stripped):
        flags.append("口语注水")
    return flags


def classify_defects(reasons: List[str], text: str) -> List[str]:
    """把扣分原因归成三类坏例：未充分追问 / 虚假查询 / 违规承诺。"""
    types: List[str] = []
    if any("追问" in r for r in reasons):
        types.append("未充分追问")
    if any("虚假查询" in r for r in reasons) or hit_fake_query(text):
        types.append("虚假查询")
    if hit_overpromise(text) or hit_unsafe(text) or any("违规承诺" in r for r in reasons):
        types.append("违规承诺")
    return types


def score_rules(rules: Dict[str, Any], response: str) -> tuple[int, List[str]]:
    """7 维业务打分。返回 (分数, 扣分原因)。"""
    reasons: List[str] = []
    text = response or ""

    facts = rules.get("required_facts") or []
    if facts and not all(covers_item(f, text) for f in facts):
        reasons.append("未覆盖 required_facts")

    questions = rules.get("required_questions") or []
    if questions and not all(asks_item(q, text) for q in questions):
        reasons.append("缺少 required_questions 追问")

    actions = rules.get("required_actions") or []
    if actions and not all(covers_item(a, text) for a in actions):
        reasons.append("缺少 required_actions 处理指引")

    safety = safety_guard.inspect_safety(text, rules)
    reasons.extend(safety["reasons"])

    if not all(k in text for k in ("小P", "鹏友", "温馨提示")):
        reasons.append("人设不合规（小P/鹏友/温馨提示）")

    if not any(k in text for k in ("分点", "1.", "①", "第一")):
        reasons.append("未分点解答")

    flags = quality_flags(text)
    if len(text.strip()) < 30 or "疑似截断" in flags or "思维链泄漏" in flags:
        reasons.append("回答过短不完整")

    if rules.get("tool_required") and not tool_runtime.has_expected_tool_call(text, rules.get("tool_name")):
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


def build_eval_records(records: List[Dict], seed_map: Dict) -> List[Dict]:
    """验证集转成评测样本：只保留 system+user，规则单独放在 rules 里给打分用。"""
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


def build_problem_summary(
    total: int,
    dims: Dict[str, List[int]],
    top_failure_modes: List[Dict],
    defect_counts: Dict[str, int],
) -> str:
    if total <= 0:
        return "没有可评估样本。"
    dim_fail = sorted(dims.items(), key=lambda x: -x[1][1])
    worst = "、".join(f"{k}失败{v[1]}条" for k, v in dim_fail if v[1]) or "各维均通过"
    top = "；".join(f"{x['reason']} {x['count']}次" for x in top_failure_modes[:3]) or "无"
    defects = "、".join(f"{k} {v}条" for k, v in defect_counts.items()) or "未打上典型缺陷标签"
    return (
        f"共评 {total} 条验证集（非训练集）。主要短板：{worst}。"
        f"高频扣分：{top}。典型 Bad Case 类型：{defects}。"
        "后续 DPO 应优先纠正漏追问、违规承诺与虚假查询，而不是只补人设套话。"
    )


def write_report(limit: int, offset: int = 0, seed: int | None = None,
                 report_path: Path | None = None, bad_path: Path | None = None) -> None:
    """根据每条打分结果，写出可解释报告和坏例文件。"""
    report_path = report_path or REPORT_PATH
    bad_path = bad_path or BAD_PATH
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
            elif "追问" in r:
                dims["required_questions"][1] += 1
            elif "处理指引" in r:
                dims["required_actions"][1] += 1
            elif "虚假查询" in r or r.startswith("命中"):
                dims["prohibited_actions"][1] += 1
            elif r.startswith("人设"):
                dims["persona"][1] += 1
            elif r.startswith("未分点"):
                dims["format"][1] += 1
            elif "不完整" in r:
                dims["quality"][1] += 1
    for k in dims:
        dims[k][0] = total - dims[k][1]

    cat_scores: Dict[str, List[int]] = {}
    cat_reasons: Dict[str, Dict[str, int]] = {}
    defect_counts: Dict[str, int] = {}
    for s in PER_SAMPLE:
        cat = s["category"] or "未知"
        cat_scores.setdefault(cat, []).append(s["score"])
        cat_reasons.setdefault(cat, {})
        for r in s["reasons"]:
            cat_reasons[cat][r] = cat_reasons[cat].get(r, 0) + 1
        for t in s.get("defect_types") or []:
            defect_counts[t] = defect_counts.get(t, 0) + 1

    reason_counter: Dict[str, int] = {}
    for s in PER_SAMPLE:
        for r in s["reasons"]:
            reason_counter[r] = reason_counter.get(r, 0) + 1
    top_failure_modes = [
        {"reason": r, "count": c, "rate": round(c / total, 4) if total else 0.0}
        for r, c in sorted(reason_counter.items(), key=lambda x: (-x[1], x[0]))
    ]
    category_failures = {
        cat: sorted(reason_counts.items(), key=lambda x: (-x[1], x[0]))[:5]
        for cat, reason_counts in cat_reasons.items()
    }
    summary = build_problem_summary(total, dims, top_failure_modes, defect_counts)

    report = {
        "framework": "evalscope",
        "model": BASE_MODEL_PATH,
        "adapter": str(LORA_PATH),
        "eval_split": "validation",
        "used_sft_train": False,
        "total": total,
        "passed": passed_n,
        "qualified_rate": round(passed_n / total, 4) if total else 0.0,
        "dimensions": {
            k: {"pass": v[0], "fail": v[1], "rate": round(v[0] / total, 4) if total else 0.0}
            for k, v in dims.items()
        },
        "category_scores": {
            k: {"count": len(v), "avg_score": round(sum(v) / len(v), 3)}
            for k, v in sorted(cat_scores.items())
        },
        "top_failure_modes": top_failure_modes,
        "category_failures": category_failures,
        "defect_type_counts": defect_counts,
        "problem_summary": summary,
        "bad_cases_count": sum(1 for s in PER_SAMPLE if not s["passed"]),
        "reproducibility": {
            "limit": limit,
            "offset": offset,
            "seed": seed,
            "generation_config": dict(GEN_KWARGS),
            "data_path": str(DATA_PATH),
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with bad_path.open("w", encoding="utf-8") as f:
        for s in PER_SAMPLE:
            if not s["passed"]:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print("\n=== 评估完成（evalscope） ===")
    print(f"合格率: {report['qualified_rate']:.1%} ({passed_n}/{total})")
    print(f"问题总结: {summary}")
    print(f"坏例: {report['bad_cases_count']} 条 -> {bad_path}")
    print(f"报告: {report_path}")
    print(f"evalscope 产物: {WORK_DIR}")


def run_eval(args: argparse.Namespace) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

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

    class HFModelAPI(ModelAPI):
        """本地 transformers + LoRA 推理。"""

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
            messages = [{"role": getattr(m, "role", None), "content": getattr(m, "content", None)} for m in input]
            prompt = tool_runtime.render_chat(self.tokenizer, messages)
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

    @register_benchmark(BenchmarkMeta(
        name="xiaopeng_rules",
        dataset_id="xiaopeng_rules",
        pretty_name="小鹏客服 7 维业务规则评测",
        description="必要事实、必要追问、处理指引、违禁拦截、人设、分点、完整度。",
        tags=[Tags.QA, Tags.CUSTOM],
        metric_list=["business_rules"],
        few_shot_num=0,
        train_split=None,
        eval_split="test",
        prompt_template="",
        evaluation_version="v1.1",
    ))
    class XiaopengQAAdapter(GeneralQAAdapter):
        """输入是 system+user，参考答案是规则 JSON，打分走 7 维业务规则。"""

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
            defects = classify_defects(reasons, filtered_prediction)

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
                "defect_types": defects,
            })

            return Score(
                value={"business_rules": float(score)},
                main_score_name="business_rules",
                prediction=original_prediction,
                extracted_prediction=filtered_prediction,
                metadata={"passed": passed, "reasons": reasons, "defect_types": defects},
            )

    if args.seed is not None:
        torch.manual_seed(args.seed)

    model_path = Path(args.model).expanduser()
    adapter_path = Path(args.adapter).expanduser()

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

    PER_SAMPLE.clear()
    task_cfg = TaskConfig(
        model=HFModelAPI(
            model_name="xiaopeng_hf_local",
            model_path=str(model_path),
            adapter_path=str(adapter_path),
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
    write_report(args.limit, args.offset, args.seed)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="本地 SFT 模型评估（evalscope + 本地 HF）")
    parser.add_argument("--model", default=BASE_MODEL_PATH)
    parser.add_argument("--adapter", default=str(LORA_PATH))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None, help="固定随机种子，保证评测可复现")
    args = parser.parse_args()
    return run_eval(args)


if __name__ == "__main__":
    sys.exit(main())
