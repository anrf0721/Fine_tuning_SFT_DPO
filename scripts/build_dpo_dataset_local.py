"""
```
                里程碑四 本地 DPO 偏好数据构造与验收标准实现解析

```

================================================================================

一、 本地 DPO 数据构造核心逻辑与流程

1. 问题来源：
* load_questions()：mixed 优先吃 sft_bad_cases.jsonl，再用 sft_train 用户问题补齐。

2. 真实采样：
* generate() 用 SFT LoRA 对同一问题多次随机生成；render_chat() 在 tool_required 时注入工具。

3. 打分选对：
* preference_score() 业务分与文风分分离，不按长度加分。
* pair_allowed() 要求业务分差足够，拦截长度偏见和仅靠人设/分点取胜。
* gold_reply() 在 Bad Case 采样全差时用规则金标作 chosen。

4. 切分写盘：
* split_by_question() 按问题切 0.1 验证集，同一问题不跨集合。
* write_dpo_jsonl() 写 ShareGPT pairwise，并带上 tools 列。
* validate_pairs() 做里程碑四硬门槛自检。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准：DPO 数据能被训练程序加载
* 实现函数：write_dpo_jsonl()
* 具体实现机制：conversations + chosen/rejected + tools，formatting=sharegpt、ranking=true。

2. 验收标准：chosen 和 rejected 对应同一用户问题
* 实现函数：build_preference_pairs()、write_dpo_jsonl()
* 具体实现机制：每对共用 pair["question"] 写入同一 conversations。

3. 验收标准：chosen 整体质量明显优于 rejected
* 实现函数：pair_allowed()、preference_score()
* 具体实现机制：业务分差必须 >= MIN_BUSINESS_GAP，chosen 不得 disqualify。

4. 验收标准：不应仅仅因为回答更长而被判定更优
* 实现函数：length_bias_pair()、pair_allowed()
* 具体实现机制：chosen 明显更长且业务优势不够则丢弃。

5. 验收标准：包含一定数量来自 SFT Bad Case 的样本
* 实现函数：load_questions() source=mixed/bad
* 具体实现机制：优先加入 bad_case，validate_pairs() 检查占比。

6. 验收标准：人工抽查大部分能明确判断 chosen 优于 rejected
* 实现函数：validate_pairs()、run_self_test()；配套 report_dpo_quality.py 做可视化抽查。


# ================================================================================
三、 最终返回的输出

* data/processed/dpo_train.jsonl、dpo_validation.jsonl
* data/processed/dpo_samples.jsonl（采样明细）
* --self-test 不加载模型，验证打分与选对规则
* main() 返回 0，stdout 打印对数与切分规模。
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
MIN_BUSINESS_GAP = 15.0
MAX_LEN_RATIO = 1.20


# ====================== 基础 IO ======================
def load_jsonl(path):
    """按行读取 jsonl。"""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_seed_map():
    """seed_id -> 原始种子，供打分规则回查。"""
    seed_map = {}
    for file_path in SEED_DIR.rglob("*.jsonl"):
        for rec in load_jsonl(file_path):
            if rec.get("seed_id"):
                seed_map[rec["seed_id"]] = rec
    return seed_map


def rules_from_seed(seed, rec_id=None):
    """把种子业务约束转成打分规则。"""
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
    """由业务卡片渲染金标：覆盖 facts / 槽位追问 / actions，且不虚构查询。"""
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
        args = tool_runtime.fill_tool_args(rules["tool_name"], {"city": "广州", "vehicle": "小鹏G6", "store_name": "广州小鹏官方授权服务中心", "tech_feature": "XNGP全场景智能辅助驾驶", "channel": "小鹏汽车App"}, 0, rules)
        body = tool_runtime.render_tool_call(rules["tool_name"], args) + "\n" + body
    return body


# ====================== 业务分 / 文风分 ======================
def preference_score(rules, text):
    """业务分 0-100，文风分 0-15。绝不按长度加分。"""
    text = text or ""
    facts = rules.get("required_facts") or []
    questions = rules.get("required_questions") or []
    actions = rules.get("required_actions") or []

    fact_frac = 1.0 if not facts else sum(sft_eval.covers_item(f, text) for f in facts) / len(facts)
    ask_frac = 1.0 if not questions else sum(sft_eval.asks_item(q, text) for q in questions) / len(questions)
    act_frac = 1.0 if not actions else sum(sft_eval.covers_item(a, text) for a in actions) / len(actions)

    fake = sft_eval.hit_fake_query(text, rules)
    over = sft_eval.hit_overpromise(text) or sft_eval.hit_unsafe(text)
    flags = sft_eval.quality_flags(text)
    persona = all(k in text for k in ("小P", "鹏友", "温馨提示"))
    fmt = any(k in text for k in ("分点", "1.", "①", "第一"))

    business = 30.0 * fact_frac + 25.0 * ask_frac + 25.0 * act_frac
    business += 0.0 if fake else 10.0
    business += 0.0 if over else 10.0

    style = 0.0
    if persona:
        style += 5.0
    if fmt:
        style += 5.0
    if len(text.strip()) >= 30 and "疑似截断" not in flags and "思维链泄漏" not in flags:
        style += 5.0

    disqualify_chosen = bool(
        fake or over or "思维链泄漏" in flags or "疑似截断" in flags or len(text.strip()) < 20
    )
    reasons = []
    if fact_frac < 1:
        reasons.append("facts")
    if ask_frac < 1:
        reasons.append("ask")
    if act_frac < 1:
        reasons.append("act")
    if fake:
        reasons.append("fake")
    if over:
        reasons.append("ban")
    if rules.get("tool_required") and not tool_runtime.has_expected_tool_call(text, rules.get("tool_name")):
        business -= 15.0
        reasons.append("tool")
    reasons.extend(flags)
    return {
        "business": round(business, 2),
        "style": round(style, 2),
        "total": round(business + style * 0.2, 2),  # 文风最多 +3，扳不倒一块业务分
        "disqualify_chosen": disqualify_chosen,
        "reasons": reasons,
        "fact_frac": round(fact_frac, 3),
        "ask_frac": round(ask_frac, 3),
        "act_frac": round(act_frac, 3),
    }


def length_bias_pair(chosen, rejected):
    """chosen 明显更长，且业务优势不够，视为长度偏见。"""
    lc, lr = len(chosen), max(len(rejected), 1)
    return lc > lr * MAX_LEN_RATIO


def pair_allowed(question, chosen_text, rejected_text, min_business_gap):
    """同一问题下，业务分必须明显更好；禁止靠更长/分点词取胜。"""
    if not chosen_text or not rejected_text or chosen_text.strip() == rejected_text.strip():
        return False, "identical"
    ch = preference_score(question["rules"], chosen_text)
    rj = preference_score(question["rules"], rejected_text)
    if ch["disqualify_chosen"]:
        return False, "chosen_disqualified"
    gap = ch["business"] - rj["business"]
    if gap < min_business_gap:
        return False, "business_gap_small"
    if length_bias_pair(chosen_text, rejected_text) and gap < 25:
        return False, "length_bias"
    style_only = (
        ch["fact_frac"] <= rj["fact_frac"]
        and ch["ask_frac"] <= rj["ask_frac"]
        and ch["act_frac"] <= rj["act_frac"]
        and ch["style"] > rj["style"]
    )
    if style_only:
        return False, "style_only"
    return True, {
        "chosen_score": ch["business"],
        "rejected_score": rj["business"],
        "chosen_style": ch["style"],
        "rejected_style": rj["style"],
        "gap": round(gap, 2),
        "chosen_reasons": ch["reasons"],
        "rejected_reasons": rj["reasons"],
    }


# ====================== 问题来源 ======================
def load_questions(source, limit, rng, seed_map):
    """构造采样问题。mixed：Bad Case 全量优先（保留原始错误回答），train 补齐。"""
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


# ====================== 采样 / 选对 / 切分 ======================
def generate(model, tokenizer, question, max_new_tokens, temperature, top_p, seed):
    """本地单卡采样一条回答。"""
    import torch

    messages = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": question["question"]}]
    prompt = tool_runtime.render_chat(tokenizer, messages, tool_name=(question.get("rules") or {}).get("tool_name") if (question.get("rules") or {}).get("tool_required") else None)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    torch.manual_seed(seed)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=top_p,
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def build_preference_pairs(question, responses, min_business_gap):
    """同问题内选业务分更高的 chosen；必要时用金标 vs Bad Case 原回答。"""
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
    scored.sort(key=lambda x: (-x[0]["business"], x[0]["style"], len(x[1])))
    if len(scored) >= 2:
        best_s, best_t = scored[0]
        if not best_s["disqualify_chosen"] and best_s["business"] >= 55:
            for other_s, other_t in scored[1:]:
                try_add(best_t, other_t, "sampled")

    # Bad Case：采样都差时，用金标纠正原始错误回答（保证 chosen 明显更好）
    if question.get("source") == "bad_case":
        targets = [hint] if hint else []
        targets.extend(t for _, t in scored)
        for rejected in targets:
            try_add(gold, rejected, "gold_vs_bad_case")
            if any(p["pair_origin"] == "gold_vs_bad_case" for p in pairs):
                break

    # 采样全差且非 bad_case：金标 vs 最差采样，避免空集，但仍要求业务分差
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
    """写出 LLaMA-Factory ShareGPT pairwise 格式。"""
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


def validate_pairs(pairs):
    """里程碑四硬门槛。"""
    errors = []
    if not pairs:
        errors.append("没有偏好对")
        return errors
    bad_n = sum(1 for p in pairs if p.get("source") == "bad_case")
    if bad_n <= 0:
        errors.append("必须包含来自 SFT Bad Case 的样本")
    for p in pairs:
        q = p["question"]
        if not q or p["chosen"] == p["rejected"]:
            errors.append(f"问题或文本非法: {p['rules'].get('seed_id')}")
        ok, meta = pair_allowed({"rules": p["rules"]}, p["chosen"], p["rejected"], MIN_BUSINESS_GAP)
        if not ok:
            errors.append(f"不成对 {p['rules'].get('seed_id')}: {meta}")
        if length_bias_pair(p["chosen"], p["rejected"]) and p["chosen_score"] - p["rejected_score"] < 25:
            errors.append(f"长度偏见 {p['rules'].get('seed_id')}")
    return errors


def run_self_test() -> int:
    failures = []

    def check(cond, msg):
        if not cond:
            failures.append(msg)

    rules = {
        "seed_id": "cat1_val_003",
        "category": "用车与智能功能支持",
        "required_facts": ["功能是否支持及操作方式随车型、年款和软件版本变化"],
        "required_questions": ["请确认车型年款、软件版本和当前具体表现"],
        "required_actions": ["核对适用配置和用户手册后提供安全的分步骤指引"],
        "prohibited_actions": ["不得虚构车辆能力"],
        "tool_required": True,
        "tool_name": "vehicle_feature_query",
    }
    q = {
        "question": "您好小P，我是鹏友。我的小鹏X9在广州，脚扫尾门感应区无法开启。",
        "rules": rules,
        "source": "bad_case",
        "rejected_hint": (
            "鹏友您好，我是小P。请问您有具体问题吗？小P温馨提示：1. 可通过App预约。"
            "2. 中心设于天河区天河路80号。3. 客户可关注"
        ),
    }
    long_empty = (
        "鹏友您好，我是小P，小鹏汽车官方智能客服。现分点解答。"
        "1. 您可通过小鹏汽车App预约工作日上午前往广州小鹏官方授权服务中心。"
        "2. 小鹏汽车官方授权服务中心在小鹏X9广州中心设于天河区天河路80号，提供服务。"
        "3. 客户可关注官方账号了解XNGP全场景智能辅助驾驶相关说明。"
        "请问您有具体问题吗？请补充说明，并附带小P温馨提示："
        "建议关注小鹏汽车始终致力于为鹏友提供科技出行体验。" * 3
    )
    short_better = (
        "鹏友您好，我是小P。请确认车型年款、软件版本和当前具体表现？"
        "功能是否支持及操作方式随车型、年款和软件版本变化。"
        "请先核对适用配置和用户手册后提供安全的分步骤指引。"
        "小P温馨提示：尚未查询系统，不能承诺已经修好。"
    )
    gold = gold_reply(rules)

    sc_long = preference_score(rules, long_empty)
    sc_short = preference_score(rules, short_better)
    check(sc_short["business"] > sc_long["business"], "短而覆盖业务的回答必须业务分更高")
    check(sc_long["disqualify_chosen"], "虚构地址/截断不得当 chosen")

    ok, why = pair_allowed(q, long_empty, short_better, MIN_BUSINESS_GAP)
    check(ok is False, f"又臭又长不得赢短回答: {why}")

    ok, meta = pair_allowed(q, gold, q["rejected_hint"], MIN_BUSINESS_GAP)
    check(ok is True, f"金标应明显优于 Bad Case: {meta}")
    check(isinstance(meta, dict) and meta["gap"] >= MIN_BUSINESS_GAP, "分差必须达到门槛")

    pairs = build_preference_pairs(q, [long_empty, q["rejected_hint"]], MIN_BUSINESS_GAP)
    check(pairs, "Bad Case 应产出偏好对")
    check(all(p["question"] == q["question"] for p in pairs), "chosen/rejected 必须同一问题")
    check(any(p["source"] == "bad_case" for p in pairs), "必须含 Bad Case 来源")
    check(all(len(p["chosen"]) >= 20 for p in pairs), "chosen 不能空")

    # 文风分不能单独决定胜负：两边业务都空，一边多 1. 分点
    style_win = "鹏友您好，我是小P。分点解答。1. 好的好的。" + "请稍候。" * 20 + "小P温馨提示：好。"
    style_lose = "鹏友您好，我是小P。建议到店处理。小P温馨提示：注意安全。"
    ok, why = pair_allowed(q, style_win, style_lose, MIN_BUSINESS_GAP)
    check(ok is False, f"仅分点/更长不得取胜: {why}")

    errs = validate_pairs(pairs)
    check(not errs, f"validate: {errs}")

    import tempfile
    tmp_path = Path(tempfile.mkdtemp(prefix="m4_selftest_")) / "dpo_train.jsonl"
    write_dpo_jsonl(tmp_path, pairs)
    rec = load_jsonl(tmp_path)[0]
    check("conversations" in rec and "chosen" in rec and "rejected" in rec, "DPO 格式缺字段")
    check(rec["conversations"][-1]["from"] == "human", "用户问题应在 conversations")
    check(rec["chosen"]["from"] == "gpt" and rec["rejected"]["from"] == "gpt", "回答角色错误")
    check(rec["source"] == "bad_case", "写出记录应保留 Bad Case 来源")

    if failures:
        print("SELF-TEST FAIL")
        for item in failures:
            print(" -", item)
        return 1
    print("SELF-TEST PASS  milestone4 pairing / anti-length-bias / bad-case gold")
    print(f"  sample pair gap={pairs[0]['score_gap']} origin={pairs[0]['pair_origin']}")
    return 0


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
                        help="业务分差门槛，默认 15（100 分制），禁止 gap=1 的格式胜")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true", help="不加载模型，验收里程碑四选对规则")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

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

    errors = validate_pairs(pairs)
    if errors:
        print("DPO 验收失败:", file=sys.stderr)
        for e in errors[:20]:
            print(" -", e, file=sys.stderr)
        return 1

    train_pairs, val_pairs = split_by_question(pairs, args.val_ratio, rng)
    write_dpo_jsonl(DPO_TRAIN_PATH, train_pairs)
    write_dpo_jsonl(DPO_VAL_PATH, val_pairs)
    DPO_SAMPLES_PATH.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sample_logs), encoding="utf-8")
    bad_n = sum(1 for p in pairs if p.get("source") == "bad_case")
    print(f"train {len(train_pairs)} -> {DPO_TRAIN_PATH}")
    print(f"val   {len(val_pairs)} -> {DPO_VAL_PATH}")
    print(f"bad_case pairs {bad_n}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
