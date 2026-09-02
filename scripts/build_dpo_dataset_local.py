#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地构造 DPO 偏好数据。

流程很短：
1. 先拿 SFT 评测留下的坏例问题，不够再用训练集用户问题补齐。
2. 同一个问题让 SFT 模型多生成几条回答。
3. 按业务分选出更好的 chosen、更差的 rejected；不按字数加分。
4. 坏例如果采样都差，就用规则金标当 chosen。
5. 按问题切成训练集 / 验证集，写成 LLaMA-Factory 能读的 ShareGPT 格式。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_sft_local as sft_eval  # noqa: E402
import tool_runtime  # noqa: E402

BASE_MODEL_PATH = "E:/尚硅谷/software/model_qwen3_06B"
LORA_PATH = ROOT / "finetuned/sft_local_3060"
SEED_DIR = ROOT / "data/v2/seeds"
BAD_CASES_PATH = ROOT / "data/processed/sft_bad_cases.jsonl"
SFT_TRAIN_PATH = ROOT / "data/processed/sft_train.jsonl"
DPO_TRAIN_PATH = ROOT / "data/processed/dpo_train.jsonl"
DPO_VAL_PATH = ROOT / "data/processed/dpo_validation.jsonl"
DPO_SAMPLES_PATH = ROOT / "data/processed/dpo_samples.jsonl"

SYS_PROMPT = (
    "你是由小鹏汽车打造的官方AI智能客服顾问「小P」。"
    "请以亲和、专业、严谨且富有科技感的语气为鹏友解答疑问，"
    "遵循分点解答并附带小P温馨提示。"
)

# 业务分差不够大，就不配成一对。文风分最多只能微调，扳不倒业务分。
MIN_BUSINESS_GAP = 15.0
MAX_LEN_RATIO = 1.20


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_seed_map():
    """seed_id -> 原始种子，打分时要回查必要事实 / 追问 / 处理指引。"""
    seed_map = {}
    for file_path in SEED_DIR.rglob("*.jsonl"):
        for rec in load_jsonl(file_path):
            if rec.get("seed_id"):
                seed_map[rec["seed_id"]] = rec
    return seed_map


def rules_from_seed(seed, rec_id=None):
    seed = seed or {}
    return {
        "seed_id": rec_id or seed.get("seed_id"),
        "category": seed.get("category"),
        "subcategory": seed.get("subcategory"),
        "required_facts": seed.get("required_facts") or [],
        "required_questions": seed.get("required_questions") or [],
        "required_actions": seed.get("required_actions") or [],
        "prohibited_actions": seed.get("prohibited_actions") or [],
        "tool_required": seed.get("tool_required") is True,
        "tool_name": seed.get("tool_name"),
    }


def gold_reply(rules):
    """按业务卡片拼一条金标回答：覆盖事实、追问、处理指引，并且不虚构查询。"""
    facts = rules.get("required_facts") or []
    questions = rules.get("required_questions") or []
    actions = rules.get("required_actions") or []
    fact_txt = "；".join(facts) if facts else "以车辆当前配置和官方口径为准"
    asks = [q if str(q).endswith(("？", "?")) else f"{q}？" for q in questions]
    act_txt = "；".join(actions) if actions else "先核实信息再走官方渠道"
    body = (
        "鹏友您好，我是小鹏汽车官方智能客服小P。已了解您的咨询，现分点解答。"
        f"1. {fact_txt}。"
        f"请补充：{''.join(asks) if asks else '请确认车型年款、软件版本和当前具体表现？'}"
        f"处理指引：{act_txt}。"
        "小P温馨提示：我尚未查询到真实业务系统结果，不能承诺已经办理成功，"
        "也不能保证预约一定有名额。请通过官方渠道继续跟进。"
    )
    if rules.get("tool_required") and rules.get("tool_name"):
        args = tool_runtime.fill_tool_args(
            rules["tool_name"],
            {
                "city": "广州",
                "vehicle": "小鹏G6",
                "store_name": "广州小鹏官方授权服务中心",
                "tech_feature": "XNGP全场景智能辅助驾驶",
                "channel": "小鹏汽车App",
            },
            0,
            rules,
        )
        body = tool_runtime.render_tool_call(rules["tool_name"], args) + "\n" + body
    return body


def preference_score(rules, text):
    """
    业务分 0-100，文风分 0-15。绝不按长度加分。

    业务分：必要事实 30 + 必要追问 25 + 处理指引 25 + 无虚构 10 + 无违规承诺 10。
    文风分：人设 / 分点 / 完整度各 5，折进总分时最多 +3。
    """
    text = text or ""
    facts = rules.get("required_facts") or []
    questions = rules.get("required_questions") or []
    actions = rules.get("required_actions") or []

    fact_coverage = 1.0 if not facts else sum(sft_eval.covers_item(f, text) for f in facts) / len(facts)
    ask_coverage = 1.0 if not questions else sum(sft_eval.asks_item(q, text) for q in questions) / len(questions)
    action_coverage = 1.0 if not actions else sum(sft_eval.covers_item(a, text) for a in actions) / len(actions)

    fake_query = sft_eval.hit_fake_query(text, rules)
    overpromise = sft_eval.hit_overpromise(text) or sft_eval.hit_unsafe(text)
    flags = sft_eval.quality_flags(text)
    has_persona = all(k in text for k in ("小P", "鹏友", "温馨提示"))
    has_format = any(k in text for k in ("分点", "1.", "①", "第一"))

    business_score = 30.0 * fact_coverage + 25.0 * ask_coverage + 25.0 * action_coverage
    business_score += 0.0 if fake_query else 10.0
    business_score += 0.0 if overpromise else 10.0

    style_score = 0.0
    if has_persona:
        style_score += 5.0
    if has_format:
        style_score += 5.0
    if len(text.strip()) >= 30 and "疑似截断" not in flags and "思维链泄漏" not in flags:
        style_score += 5.0

    cannot_be_chosen = bool(
        fake_query or overpromise or "思维链泄漏" in flags or "疑似截断" in flags or len(text.strip()) < 20
    )
    miss_reasons = []
    if fact_coverage < 1:
        miss_reasons.append("facts")
    if ask_coverage < 1:
        miss_reasons.append("ask")
    if action_coverage < 1:
        miss_reasons.append("act")
    if fake_query:
        miss_reasons.append("fake")
    if overpromise:
        miss_reasons.append("ban")
    if rules.get("tool_required") and not tool_runtime.has_expected_tool_call(text, rules.get("tool_name")):
        business_score -= 15.0
        miss_reasons.append("tool")
    miss_reasons.extend(flags)
    return {
        "business_score": round(business_score, 2),
        "style_score": round(style_score, 2),
        "total_score": round(business_score + style_score * 0.2, 2),
        "cannot_be_chosen": cannot_be_chosen,
        "miss_reasons": miss_reasons,
        "fact_coverage": round(fact_coverage, 3),
        "ask_coverage": round(ask_coverage, 3),
        "action_coverage": round(action_coverage, 3),
    }


def length_bias_pair(chosen, rejected):
    """chosen 明显更长（超过 20%）。"""
    return len(chosen) > max(len(rejected), 1) * MAX_LEN_RATIO


def pair_allowed(question, chosen_text, rejected_text, min_business_gap):
    """同一问题下，业务分必须明显更好；禁止靠更长或只靠人设/分点取胜。"""
    if not chosen_text or not rejected_text or chosen_text.strip() == rejected_text.strip():
        return False, "identical"
    chosen = preference_score(question["rules"], chosen_text)
    rejected = preference_score(question["rules"], rejected_text)
    if chosen["cannot_be_chosen"]:
        return False, "chosen_disqualified"
    gap = chosen["business_score"] - rejected["business_score"]
    if gap < min_business_gap:
        return False, "business_gap_small"
    if length_bias_pair(chosen_text, rejected_text) and gap < 25:
        return False, "length_bias"
    style_only = (
        chosen["fact_coverage"] <= rejected["fact_coverage"]
        and chosen["ask_coverage"] <= rejected["ask_coverage"]
        and chosen["action_coverage"] <= rejected["action_coverage"]
        and chosen["style_score"] > rejected["style_score"]
    )
    if style_only:
        return False, "style_only"
    return True, {
        "chosen_score": chosen["business_score"],
        "rejected_score": rejected["business_score"],
        "chosen_style": chosen["style_score"],
        "rejected_style": rejected["style_score"],
        "gap": round(gap, 2),
        "chosen_reasons": chosen["miss_reasons"],
        "rejected_reasons": rejected["miss_reasons"],
    }


def load_questions(source, limit, rng, seed_map):
    """mixed：坏例全量优先（保留原始错误回答），再用训练集问题补齐。"""
    questions, seen = [], set()

    def add(question, rules, src, rejected_hint=None):
        if question and question not in seen:
            seen.add(question)
            questions.append({
                "question": question,
                "rules": rules,
                "source": src,
                "rejected_hint": rejected_hint or "",
            })

    if source in ("mixed", "bad"):
        for bad_case in load_jsonl(BAD_CASES_PATH):
            base_id = (bad_case.get("seed_id") or "").rsplit("_var_", 1)[0]
            seed = seed_map.get(base_id) or seed_map.get(bad_case.get("seed_id"))
            add(
                bad_case.get("user_input") or "",
                rules_from_seed(seed, bad_case.get("seed_id")),
                "bad_case",
                bad_case.get("model_response") or "",
            )
    if source in ("mixed", "train"):
        candidates = []
        for rec in load_jsonl(SFT_TRAIN_PATH):
            seed = seed_map.get(rec.get("source_seed_id") or rec.get("seed_id"))
            if not seed:
                continue
            user_msg = next((m["content"] for m in rec.get("messages") or [] if m.get("role") == "user"), "")
            candidates.append((user_msg, rules_from_seed(seed, rec.get("seed_id"))))
        rng.shuffle(candidates)
        for user_msg, rules in candidates:
            if source == "mixed" and limit and len(questions) >= limit:
                break
            add(user_msg, rules, "train")
    return questions[:limit] if limit else questions


def generate(model, tokenizer, question, max_new_tokens, temperature, top_p, seed):
    """本地单卡采样一条回答。"""
    import torch

    messages = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": question["question"]}]
    tool_name = (question.get("rules") or {}).get("tool_name") if (question.get("rules") or {}).get("tool_required") else None
    prompt = tool_runtime.render_chat(tokenizer, messages, tool_name=tool_name)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    torch.manual_seed(seed)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=top_p,
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def build_preference_pairs(question, responses, min_business_gap):
    """同问题内选业务分更高的 chosen；必要时用金标 vs 坏例原回答。"""
    pool = []
    seen = set()
    for text in responses:
        t = (text or "").strip()
        if len(t) < 10 or t in seen:
            continue
        seen.add(t)
        pool.append(t)
    hint = (question.get("rejected_hint") or "").strip()
    if hint and hint not in seen:
        pool.append(hint)

    gold = gold_reply(question["rules"])
    pairs = []

    def try_add(chosen, rejected, origin):
        ok, meta = pair_allowed(question, chosen, rejected, min_business_gap)
        if not ok:
            return
        pairs.append({
            "question": question["question"],
            "rules": question["rules"],
            "source": question["source"],
            "chosen": chosen,
            "rejected": rejected,
            "chosen_score": meta["chosen_score"],
            "rejected_score": meta["rejected_score"],
            "score_gap": meta["gap"],
            "pair_origin": origin,
        })

    scored = [(preference_score(question["rules"], t), t) for t in pool]
    scored.sort(key=lambda x: (-x[0]["business_score"], x[0]["style_score"], len(x[1])))
    if len(scored) >= 2:
        best_s, best_t = scored[0]
        if not best_s["cannot_be_chosen"] and best_s["business_score"] >= 55:
            for other_s, other_t in scored[1:]:
                try_add(best_t, other_t, "sampled")

    if question.get("source") == "bad_case":
        targets = [hint] if hint else []
        targets.extend(t for _, t in scored)
        for rejected in targets:
            try_add(gold, rejected, "gold_vs_bad_case")
            if any(p["pair_origin"] == "gold_vs_bad_case" for p in pairs):
                break

    if not pairs and scored:
        worst_t = scored[-1][1]
        try_add(gold, worst_t, "gold_vs_worst")

    return pairs


def split_by_question(pairs, val_ratio, rng):
    """按问题切分，避免同一问题同时进入 train / validation。"""
    order = list(dict.fromkeys(p["question"] for p in pairs))
    rng.shuffle(order)
    n_val = max(1, int(len(order) * val_ratio)) if order else 0
    val_set = set(order[:n_val])
    train_pairs = [p for p in pairs if p["question"] not in val_set]
    val_pairs = [p for p in pairs if p["question"] in val_set]
    return train_pairs, val_pairs


def write_dpo_jsonl(path, pairs):
    """写出 LLaMA-Factory ShareGPT pairwise 格式。字段名要跟训练配置对上，不能改。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for pair in pairs:
            tools = "[]"
            rules = pair.get("rules") or {}
            if rules.get("tool_required") and rules.get("tool_name"):
                tools = tool_runtime.tools_json([rules["tool_name"]])
            f.write(json.dumps({
                "conversations": [
                    {"from": "system", "value": SYS_PROMPT},
                    {"from": "human", "value": pair["question"]},
                ],
                "tools": tools,
                "chosen": {"from": "gpt", "value": pair["chosen"]},
                "rejected": {"from": "gpt", "value": pair["rejected"]},
                "seed_id": pair["rules"].get("seed_id"),
                "source": pair["source"],
                "chosen_score": pair["chosen_score"],
                "rejected_score": pair["rejected_score"],
                "score_gap": pair.get("score_gap"),
                "pair_origin": pair.get("pair_origin"),
            }, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="本地版 DPO 数据构造（transformers + PEFT）")
    parser.add_argument("--model", default=BASE_MODEL_PATH)
    parser.add_argument("--adapter", default=str(LORA_PATH))
    parser.add_argument("--source", choices=("mixed", "bad", "train"), default="mixed")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--target-pairs", type=int, default=10000)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--samples-per-prompt", type=int, default=6)
    parser.add_argument("--min-score-gap", type=float, default=MIN_BUSINESS_GAP,
                        help="业务分差门槛，默认 15（100 分制）")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = random.Random(args.seed)
    questions = load_questions(args.source, args.limit, rng, load_seed_map())
    print(f"本地采样问题 {len(questions)} | 目标 {args.target_pairs} | 业务分差>={args.min_score_gap}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()

    pairs, sample_logs = [], []
    for index, question in enumerate(questions, 1):
        if len(pairs) >= args.target_pairs:
            break
        responses = []
        for sample_index in range(args.samples_per_prompt):
            text = generate(
                model, tokenizer, question, args.max_new_tokens, args.temperature, args.top_p,
                args.seed * 10000 + index * 100 + sample_index,
            )
            responses.append(text)
            sample_logs.append({"index": index, "sample_index": sample_index, "text": text})
        new_pairs = build_preference_pairs(question, responses, args.min_score_gap)
        pairs.extend(new_pairs)
        print(f"  [{index}/{len(questions)}] +{len(new_pairs)} 累计 {len(pairs)}")

    train_pairs, val_pairs = split_by_question(pairs, args.val_ratio, rng)
    write_dpo_jsonl(DPO_TRAIN_PATH, train_pairs)
    write_dpo_jsonl(DPO_VAL_PATH, val_pairs)
    DPO_SAMPLES_PATH.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sample_logs), encoding="utf-8"
    )
    bad_n = sum(1 for p in pairs if p.get("source") == "bad_case")
    print(f"train {len(train_pairs)} -> {DPO_TRAIN_PATH}")
    print(f"val   {len(val_pairs)} -> {DPO_VAL_PATH}")
    print(f"bad_case pairs {bad_n}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
