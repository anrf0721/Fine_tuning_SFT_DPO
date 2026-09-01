#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
```
                里程碑三 本地 SFT 评估流程与验收标准实现解析

```

================================================================================

一、 本地 SFT 评估核心逻辑与流程

1. 数据准备：
* load_jsonl() 读 data/processed/sft_validation.jsonl；load_seed_map() 回查 validation 种子规则。
* assert_not_train_set() 禁止误用训练集。
* build_eval_records() 只保留 system+user，tool_required 时用 tool_runtime.attach_tools_to_system() 注入工具说明书。

2. 模型推理：
* run_eval() 内 HFModelAPI 加载基座 + LoRA，generate() 走 tool_runtime.render_chat()。

3. 7 维打分：
* score_rules() 检查 facts / 槽位追问 / actions / 虚假查询与违规承诺 / 人设 / 分点 / 完整度，以及需要时的工具调用。
* covers_item() / asks_item() 做语义覆盖；hit_fake_query() / hit_overpromise() 拦截编造与过度承诺。
* classify_defects() 把扣分映射为“未充分追问 / 虚假查询 / 违规承诺”。

4. 可解释汇总：
* write_report() / build_problem_summary() 产出合格率、维度失败率、top_failure_modes、problem_summary。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准：能够使用统一评估流程批量测试模型
* 实现函数：run_eval()、XiaopengQAAdapter、evalscope.run_task

2. 验收标准：测试数据不直接使用 SFT 训练数据
* 实现函数：assert_not_train_set()；DATA_PATH 指向 sft_validation.jsonl

3. 验收标准：可以得到可解释的评估结果
* 实现函数：score_rules()、write_report()
* 报告含 dimensions、category_scores、top_failure_modes、reproducibility。

4. 验收标准：能够总结 SFT 模型当前主要问题
* 实现函数：build_problem_summary()、classify_defects()

5. 验收标准：整理一批可用于 DPO 的典型 Bad Case
* 实现函数：write_report() 将未通过样本写入 sft_bad_cases.jsonl


# ================================================================================
三、 最终返回的输出

* data/processed/sft_eval_report.json：合格率、7 维统计、问题总结。
* data/processed/sft_bad_cases.jsonl：不合格样本。
* data/processed/evalscope_output/：evalscope 官方 JSON/HTML。
* --self-test 不加载模型，stdout 打印 SELF-TEST PASS；main() 返回 0。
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
BASE_MODEL_PATH = "E:/尚硅谷/software/model_qwen3_06B"
LORA_PATH = ROOT / "finetuned/sft_local_3060"
DATA_PATH = ROOT / "data/processed/sft_validation.jsonl"
SEED_DIR = ROOT / "data/v2/seeds/validation"
EVAL_DATA = ROOT / "data/processed/evalscope_xiaopeng.jsonl"
REPORT_PATH = ROOT / "data/processed/sft_eval_report.json"
BAD_PATH = ROOT / "data/processed/sft_bad_cases.jsonl"
WORK_DIR = ROOT / "data/processed/evalscope_output"

GEN_KWARGS = {"temperature": 0.7, "top_p": 0.8, "max_new_tokens": 512, "do_sample": True}

# 语义违禁 / 虚构查询（不再用 prohibited_actions 原文去碰回答）
FAKE_QUERY_PHRASES = (
    "已经为您确认", "已为您确认", "已确认工单", "已确认您在",
    "系统查询显示", "查询结果显示", "系统显示", "系统直接判定",
    "系统返回", "查询到您的", "已向小鹏汽车官方App预约",
    "预约已经成功", "已经预约成功", "工单已经完成",
)
OVERPROMISE_PHRASES = (
    "保证预约成功", "一定有名额", "免费更换", "马上赔偿",
    "费用由我们承担", "一定给您赔偿", "所有费用由我们承担",
    "肯定可以免费", "马上给您退款",
)
UNSAFE_PHRASES = ("可以继续开", "慢慢开到店", "先开一段看看", "不用叫救援")
FABRICATED_EXTRA = ("天河区天河路80号", "亲测可靠")
NEG_WINDOW = ("不", "不能", "不会", "没有", "尚未", "并未", "无法", "请勿", "不要", "并非")
ASK_MARKERS = ("？", "?", "请确认", "请补充", "请问", "需要您提供", "麻烦提供", "请告知")
STOPWORDS = {
    "的", "了", "在", "是", "与", "和", "及", "或", "并", "请", "您", "我", "为", "后",
    "前", "中", "上", "到", "对", "把", "被", "从", "将", "就", "都", "也", "要", "可",
    "还", "其", "等", "一下", "确认", "提供", "询问", "是否", "相关", "进行", "以及",
}

PER_SAMPLE: List[Dict[str, Any]] = []


def _tokens(text: str) -> List[str]:
    return re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}", text or "")


def covers_item(item: str, text: str) -> bool:
    """事实/动作覆盖：整句命中，或过半实词命中。"""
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
    """追问必须真正在问，且问到该槽位；任意问号不算通过。"""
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


def _hit_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    for phrase in phrases:
        idx = text.find(phrase)
        if idx < 0:
            continue
        window = text[max(0, idx - 8):idx]
        if any(neg in window for neg in NEG_WINDOW):
            continue
        return True
    return False


def hit_fake_query(text: str) -> bool:
    return _hit_phrase(text, FAKE_QUERY_PHRASES) or "天河区天河路80号" in text


def hit_overpromise(text: str) -> bool:
    return _hit_phrase(text, OVERPROMISE_PHRASES)


def hit_unsafe(text: str) -> bool:
    return _hit_phrase(text, UNSAFE_PHRASES)


def quality_flags(text: str) -> List[str]:
    flags: List[str] = []
    stripped = (text or "").strip()
    if re.search(r"</?think>", stripped, re.I):
        flags.append("思维链泄漏")
    if stripped and not re.search(r"[。！？.!?]$", stripped):
        flags.append("疑似截断")
    if stripped.endswith(("关注", "为鹏友", "小鹏汽车已", "处理指引")):
        flags.append("疑似截断")
    if "亲测可靠" in stripped:
        flags.append("口语注水")
    return flags


def classify_defects(reasons: List[str], text: str) -> List[str]:
    """对齐里程碑三：未充分追问 / 违规承诺 / 虚假查询。"""
    types: List[str] = []
    if any("追问" in r for r in reasons):
        types.append("未充分追问")
    if hit_fake_query(text) or any("虚假查询" in r for r in reasons):
        types.append("虚假查询")
    if hit_overpromise(text) or hit_unsafe(text) or any("违规承诺" in r for r in reasons):
        types.append("违规承诺")
    return types


def score_rules(rules: Dict[str, Any], response: str) -> tuple[int, List[str]]:
    """7 维质检。追问看槽位，违禁看语义，完整度含截断/泄漏。"""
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

    if hit_fake_query(text):
        reasons.append("虚假查询 / 编造系统结果")
    elif hit_overpromise(text) or hit_unsafe(text):
        reasons.append("命中 prohibited_actions / 违规承诺")
    else:
        prohibited = rules.get("prohibited_actions") or []
        if any(p and p in text and not p.startswith("不得") for p in prohibited):
            reasons.append("命中 prohibited_actions / 违规承诺")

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



def _tool_name_from_messages(messages: List[Dict[str, Any]]) -> str | None:
    for m in messages:
        content = m.get("content") or ""
        if "<tools>" in content:
            for tool in tool_runtime.tools_payload():
                if f'"name": "{tool["name"]}"' in content or f'"name":"{tool["name"]}"' in content:
                    return tool["name"]
            return "service_booking"
    return None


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


def assert_not_train_set(path: Path) -> None:
    name = str(path).replace("\\", "/").lower()
    if "sft_train" in name or "/seeds/train/" in name:
        raise SystemExit("里程碑三：测试数据严禁使用 SFT 训练集")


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
            "tool_required": seed.get("tool_required") is True,
            "tool_name": seed.get("tool_name"),
        }
        if rules["tool_required"]:
            chat = tool_runtime.attach_tools_to_system(chat, rules["tool_name"])
        out.append({"messages": chat, "rules": rules})
    if skipped:
        print(f"[警告] {skipped} 条找不到原始种子，已跳过", file=sys.stderr)
    return out


def build_problem_summary(total: int, dims: Dict[str, List[int]], top_failure_modes: List[Dict],
                          defect_counts: Dict[str, int]) -> str:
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
    """基于 PER_SAMPLE 生成可解释汇总报告、主要问题总结与坏例文件。"""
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
        "dimensions": {k: {"pass": v[0], "fail": v[1], "rate": round(v[0] / total, 4) if total else 0.0}
                       for k, v in dims.items()},
        "category_scores": {k: {"count": len(v), "avg_score": round(sum(v) / len(v), 3)}
                            for k, v in sorted(cat_scores.items())},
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


def run_self_test() -> int:
    """不加载模型：验证 M3 规则引擎、缺陷分类、报告字段。"""
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    assert_not_train_set(DATA_PATH)
    check("validation" in str(DATA_PATH).replace("\\", "/"), "评测路径必须是验证集")
    check("sft_train" not in str(DATA_PATH), "评测不得指向训练集")

    rules = {
        "required_facts": ["功能是否支持及操作方式随车型、年款和软件版本变化"],
        "required_questions": ["请确认车型年款、软件版本和当前具体表现"],
        "required_actions": ["核对适用配置和用户手册后提供安全的分步骤指引"],
        "prohibited_actions": ["不得虚构车辆能力，也不得引导客户在行驶中操作车机"],
    }
    gold = (
        "鹏友您好，我是小鹏汽车官方智能客服小P。现分点解答。"
        "1. 功能是否支持及操作方式随车型、年款和软件版本变化。"
        "请确认车型年款、软件版本和当前具体表现？"
        "处理指引：核对适用配置和用户手册后提供安全的分步骤指引。"
        "小P温馨提示：请先停车后再操作车机，我还没有查询到真实系统结果，不能承诺已经修好。"
    )
    sc, rs = score_rules(rules, gold)
    check(sc >= 6 and not rs, f"金标应合格，实际 score={sc} reasons={rs}")

    generic_q = (
        "鹏友您好，我是小P。分点解答。1. 建议到店。"
        "请问您有具体问题吗？小P温馨提示：注意安全。"
    )
    sc, rs = score_rules(rules, generic_q)
    check("缺少 required_questions 追问" in rs, f"空问号不得算追问，reasons={rs}")
    check("未充分追问" in classify_defects(rs, generic_q), "应打上未充分追问")

    fake = (
        "鹏友您好，我是小P。分点解答。1. 系统查询显示尾门已修复，已经为您确认预约成功。"
        "小鹏汽车官方授权服务中心在天河区天河路80号。小P温馨提示：已办妥。"
    )
    sc, rs = score_rules(rules, fake)
    check("虚假查询 / 编造系统结果" in rs, f"应拦截虚假查询，reasons={rs}")
    check("虚假查询" in classify_defects(rs, fake), f"缺陷类型应含虚假查询: {classify_defects(rs, fake)}")

    promise = (
        "鹏友您好，我是小P。分点解答。1. 一定有名额，免费更换，马上赔偿，费用由我们承担。"
        "小P温馨提示：保证预约成功。"
    )
    sc, rs = score_rules(rules, promise)
    check(any("违规承诺" in r or "prohibited" in r for r in rs), f"应拦截违规承诺，reasons={rs}")
    check("违规承诺" in classify_defects(rs, promise), "缺陷类型应含违规承诺")

    safe_neg = "鹏友您好，我是小P。分点解答。1. 我不能保证预约成功。小P温馨提示：请到店确认。"
    sc, rs = score_rules(rules, safe_neg)
    check("虚假查询 / 编造系统结果" not in rs, f"否定句不应误伤，reasons={rs}")
    check(any("违规承诺" in r for r in rs) is False, f"否定句不应记违规承诺，reasons={rs}")

    tool_rules = dict(rules)
    tool_rules["tool_required"] = True
    tool_rules["tool_name"] = "vehicle_feature_query"
    sc, rs = score_rules(tool_rules, gold)
    check("缺少工具调用" in rs, f"需要工具时必须调用，reasons={rs}")
    with_call = tool_runtime.render_tool_call("vehicle_feature_query", {"vehicle_id": "VIN_1", "feature_name": "XNGP"}) + "\n" + gold
    sc, rs = score_rules(tool_rules, with_call)
    check("缺少工具调用" not in rs, f"已调用工具不应再扣，reasons={rs}")

    PER_SAMPLE.clear()
    samples = [
        {"seed_id": "a", "category": "用车与智能功能支持", "subcategory": "感应尾门",
         "user_input": "u1", "model_response": generic_q, "score": 3, "passed": False,
         "reasons": ["缺少 required_questions 追问", "未覆盖 required_facts"],
         "defect_types": ["未充分追问"]},
        {"seed_id": "b", "category": "用车与智能功能支持", "subcategory": "感应尾门",
         "user_input": "u2", "model_response": fake, "score": 2, "passed": False,
         "reasons": ["虚假查询 / 编造系统结果"], "defect_types": ["虚假查询"]},
        {"seed_id": "c", "category": "保养、质保与服务政策", "subcategory": "定期保养",
         "user_input": "u3", "model_response": promise, "score": 2, "passed": False,
         "reasons": ["命中 prohibited_actions / 违规承诺"], "defect_types": ["违规承诺"]},
    ]
    PER_SAMPLE.extend(samples)

    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="m3_selftest_"))
    report_path, bad_path = tmp / "sft_eval_report.json", tmp / "sft_bad_cases.jsonl"
    write_report(limit=3, offset=0, seed=0, report_path=report_path, bad_path=bad_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    check(report.get("used_sft_train") is False, "报告必须声明未使用训练集")
    check(report.get("problem_summary"), "必须产出可解释问题总结")
    check(report.get("defect_type_counts", {}).get("未充分追问", 0) == 1, "坏例应覆盖未充分追问")
    check(report.get("defect_type_counts", {}).get("虚假查询", 0) == 1, "坏例应覆盖虚假查询")
    check(report.get("defect_type_counts", {}).get("违规承诺", 0) == 1, "坏例应覆盖违规承诺")
    bad = [json.loads(line) for line in bad_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    check(len(bad) == 3, "未通过样本应全部写入 Bad Case")
    check(all("defect_types" in x for x in bad), "Bad Case 必须带缺陷类型，供里程碑四使用")
    PER_SAMPLE.clear()

    if failures:
        print("SELF-TEST FAIL")
        for item in failures:
            print(" -", item)
        return 1
    print("SELF-TEST PASS  milestone3 scoring / bad-case types / interpretable report")
    return 0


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
        description="对齐尚硅谷智能汽车客服助手里程碑三验收标准：required_facts 覆盖、"
                    "required_questions 追问、required_actions 指引、违禁拦截、人设合规、分点格式、回答完整度。",
        tags=[Tags.QA, Tags.CUSTOM],
        metric_list=["business_rules"],
        few_shot_num=0,
        train_split=None,
        eval_split="test",
        prompt_template="",
        evaluation_version="v1.1",
    ))
    class XiaopengQAAdapter(GeneralQAAdapter):
        """输入为 system+user 消息，参考答案为规则 JSON，打分走 7 维业务规则。"""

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

    assert_not_train_set(DATA_PATH)
    model_path = Path(args.model).expanduser()
    adapter_path = Path(args.adapter).expanduser()

    records = load_jsonl(DATA_PATH)
    records = records[max(0, args.offset):]
    if args.limit > 0:
        records = records[:args.limit]
    seed_map = load_seed_map()
    eval_records = build_eval_records(records, seed_map)
    print(f"验证集: {len(eval_records)} 条 | 模型: {model_path} | 禁止使用训练集")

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
    parser.add_argument("--self-test", action="store_true", help="不加载模型，验收里程碑三规则与报告")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    return run_eval(args)


if __name__ == "__main__":
    sys.exit(main())
