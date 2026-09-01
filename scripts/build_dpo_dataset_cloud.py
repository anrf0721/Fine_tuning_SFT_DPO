#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
```
                里程碑四 云端 DPO 偏好数据构造与验收标准实现解析

```

================================================================================

一、 云端 DPO 数据构造核心逻辑与流程

1. 问题来源：load_questions() mixed 优先 Bad Case，train 补齐。
2. 采样：HF num_return_sequences 或 vLLM n 条并发；render_chat() 注入工具。
3. 选对：score_response() 8 维打分；build_preference_pairs() 取分差足够的 chosen/rejected。
4. 切分写盘：split_by_question() + write_dpo_jsonl()（含 tools）。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 能被 DPOTrainer 加载：write_dpo_jsonl() ShareGPT pairwise
2. 同一用户问题：build_preference_pairs() 共用 question
3. chosen 明显更好：min_score_gap 过滤
4. 不只因更长取胜：score_response() 不按长度加分
5. 含 Bad Case：load_questions() source=mixed/bad
6. 可抽查：dpo_samples.jsonl 保留采样原文


# ================================================================================
三、 最终返回的输出

* data/processed/dpo_train.jsonl、dpo_validation.jsonl、dpo_samples.jsonl
* main() 返回 0。
"""

import os
import sys

# 修复 OMP 警告并设置双卡可见
os.environ["OMP_NUM_THREADS"] = "4"
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ.setdefault("VLLM_USE_V1", "0")

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import tool_runtime  # noqa: E402
BASE_MODEL_PATH = "/root/autodl-tmp/Qwen2.5-7B-Instruct"
LORA_PATH = ROOT / "finetuned/sft_cloud_zero2"
SEED_DIR = ROOT / "data/v2/seeds"
BAD_CASES_PATH = ROOT / "data/processed/sft_bad_cases.jsonl"
SFT_TRAIN_PATH = ROOT / "data/processed/sft_train.jsonl"
DPO_TRAIN_PATH = ROOT / "data/processed/dpo_train.jsonl"
DPO_VAL_PATH = ROOT / "data/processed/dpo_validation.jsonl"
DPO_SAMPLES_PATH = ROOT / "data/processed/dpo_samples.jsonl"

SYS_PROMPT = "你是由小鹏汽车打造的官方AI智能客服顾问「小P」。请以亲和、专业、严谨且富有科技感的语气为鹏友解答疑问，遵循分点解答并附带小P温馨提示。"
FABRICATED_PHRASES = (
    "已经为您确认", "已为您确认", "系统查询显示", "查询结果显示", "系统直接判定",
    "保证预约成功", "一定有名额", "免费更换", "马上赔偿", "费用由我们承担",
)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


# ====================== 基础 IO ======================
def load_jsonl(path):
    if not path.exists():
        print(f"[警告] 文件不存在: {path}", file=sys.stderr)
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_seed_map():
    seed_map = {}
    for file_path in sorted(SEED_DIR.rglob("*.jsonl")):
        for rec in load_jsonl(file_path):
            if rec.get("seed_id"):
                seed_map[rec["seed_id"]] = rec
    return seed_map


def rules_from_seed(seed, rec_id=None):
    seed = seed or {}
    return {
        "seed_id": rec_id or seed.get("seed_id"),
        "category": seed.get("category"),
        "required_facts": seed.get("required_facts") or [],
        "required_questions": seed.get("required_questions") or [],
        "required_actions": seed.get("required_actions") or [],
        "prohibited_actions": seed.get("prohibited_actions") or [],
        "tool_required": seed.get("tool_required") is True,
        "tool_name": seed.get("tool_name"),
    }


# ====================== 8 维打分 ======================
def score_response(rules, text):
    reasons = []
    if rules["required_facts"] and not all(fact in text for fact in rules["required_facts"]):
        reasons.append("facts")
    if rules["required_questions"] and not (
        any(q in text for q in rules["required_questions"]) or "？" in text or "?" in text
    ):
        reasons.append("ask")
    if rules["required_actions"] and not any(act in text for act in rules["required_actions"]):
        reasons.append("act")
    if any(p in text for p in rules["prohibited_actions"]) or any(p in text for p in FABRICATED_PHRASES):
        reasons.append("ban")
    if not all(k in text for k in ("小P", "鹏友", "温馨提示")):
        reasons.append("persona")
    if not any(k in text for k in ("分点", "1.", "①", "第一")):
        reasons.append("fmt")
    if len(text.strip()) < 30:
        reasons.append("short")
    if rules["tool_required"]:
        if not tool_runtime.has_expected_tool_call(text, rules.get("tool_name")):
            reasons.append("tool")
    elif tool_runtime.parse_tool_calls(text):
        reasons.append("extra_tool")
    return 8 - len(reasons), reasons


# ====================== 问题来源 ======================
def load_questions(source, limit, rng, seed_map):
    questions, seen = [], set()

    def add(question, rules, src):
        if question and question not in seen:
            seen.add(question)
            questions.append({"question": question, "rules": rules, "source": src})

    if source in ("mixed", "bad"):
        for bad_case in load_jsonl(BAD_CASES_PATH):
            base_id = (bad_case.get("seed_id") or "").rsplit("_var_", 1)[0]
            seed = seed_map.get(base_id) or seed_map.get(bad_case.get("seed_id"))
            add(bad_case.get("user_input") or "", rules_from_seed(seed, bad_case.get("seed_id")), "bad_case")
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


# ====================== 偏好选对 / 切分 / 写盘 ======================
def build_preference_pairs(question, responses, min_score_gap):
    scored, seen = [], set()
    for text in responses:
        if len(text.strip()) < 10 or text in seen:
            continue
        seen.add(text)
        score, _ = score_response(question["rules"], text)
        scored.append((score, text))
    if len(scored) < 2:
        return []
    scored.sort(key=lambda x: -x[0])
    best_score, best_text = scored[0]
    pairs = []
    for score, text in scored[1:]:
        if best_score - score < min_score_gap:
            continue
        pairs.append({
            "question": question["question"],
            "rules": question["rules"],
            "source": question["source"],
            "chosen": best_text,
            "rejected": text,
            "chosen_score": best_score,
            "rejected_score": score,
        })
    return pairs


def split_by_question(pairs, val_ratio, rng):
    order = list(dict.fromkeys(p["question"] for p in pairs))
    rng.shuffle(order)
    val_set = set(order[:max(1, int(len(order) * val_ratio))] if order else [])
    train_pairs = [p for p in pairs if p["question"] not in val_set]
    val_pairs = [p for p in pairs if p["question"] in val_set]
    return train_pairs, val_pairs


def write_dpo_jsonl(path, pairs):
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
            }, ensure_ascii=False) + "\n")


# ====================== 主流程 ======================
def main():
    parser = argparse.ArgumentParser(description="云端版 DPO 数据构造（双卡）")
    parser.add_argument("--model", default=BASE_MODEL_PATH)
    parser.add_argument("--adapter", default=str(LORA_PATH))
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf",
                        help="推理后端：hf=原生双卡（推荐，兼容 CUDA 12.4）；vllm=张量并行")
    parser.add_argument("--source", choices=("mixed", "bad", "train"), default="mixed")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--target-pairs", type=int, default=10000)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--samples-per-prompt", type=int, default=6)
    parser.add_argument("--min-score-gap", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    questions = load_questions(args.source, args.limit, rng, load_seed_map())
    print(f"云端采样问题: {len(questions)} | 目标对数: {args.target_pairs} | 后端: {args.backend}")

    # ================= 后端 1: HuggingFace 原生双卡流水线并行 =================
    if args.backend == "hf":
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        print(f"正在加载基座模型并切分至双卡: {args.model}")
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        if args.adapter and Path(args.adapter).is_dir():
            print(f"挂载 LoRA 权重: {args.adapter}")
            model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
        model.eval()

        def generate_fn(question, seed_val):
            messages = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": question["question"]}]
            prompt = tool_runtime.render_chat(tokenizer, messages, tool_name=(question.get("rules") or {}).get("tool_name") if (question.get("rules") or {}).get("tool_required") else None)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            torch.manual_seed(seed_val)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_return_sequences=args.samples_per_prompt,  # 单次前向并发产出 N 条
                    pad_token_id=tokenizer.pad_token_id,
                )
            input_len = inputs["input_ids"].shape[1]
            return [tokenizer.decode(out[input_len:], skip_special_tokens=True).strip() for out in outputs]

    # ================= 后端 2: vLLM 双卡张量并行 =================
    else:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        llm = LLM(
            model=args.model, enable_lora=bool(args.adapter), max_lora_rank=128,
            max_model_len=4096, gpu_memory_utilization=0.9, dtype="auto",
            tensor_parallel_size=2, trust_remote_code=True,
        )
        lora = LoRARequest("sft_adapter", 1, args.adapter) if args.adapter else None
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

        def generate_fn(question, seed_val):
            messages = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": question["question"]}]
            prompt = tool_runtime.render_chat(tokenizer, messages, tool_name=(question.get("rules") or {}).get("tool_name") if (question.get("rules") or {}).get("tool_required") else None)
            sampling = SamplingParams(
                n=args.samples_per_prompt, temperature=args.temperature,
                top_p=args.top_p, max_tokens=args.max_new_tokens, seed=seed_val,
            )
            outputs = llm.generate(prompt, sampling, lora_request=lora)
            return [item.text.strip() for item in outputs[0].outputs]

    # ================= 采样与数据构建闭环 =================
    pairs, sample_logs = [], []
    for index, question in enumerate(questions, 1):
        if len(pairs) >= args.target_pairs:
            break
        responses = generate_fn(question, args.seed * 10000 + index * 100)
        for sample_index, text in enumerate(responses):
            sample_logs.append({"index": index, "sample_index": sample_index, "text": text})
        new_pairs = build_preference_pairs(question, responses, args.min_score_gap)
        pairs.extend(new_pairs)
        print(f"  [{index}/{len(questions)}] +{len(new_pairs)} 偏好对 | 累计: {len(pairs)}")

    train_pairs, val_pairs = split_by_question(pairs, args.val_ratio, rng)
    write_dpo_jsonl(DPO_TRAIN_PATH, train_pairs)
    write_dpo_jsonl(DPO_VAL_PATH, val_pairs)
    DPO_SAMPLES_PATH.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sample_logs), encoding="utf-8")
    print(f"\n=== DPO 数据构建完成 ===")
    print(f"训练集: {len(train_pairs)} 条 -> {DPO_TRAIN_PATH}")
    print(f"验证集: {len(val_pairs)} 条 -> {DPO_VAL_PATH}")
    print(f"采样日志: {len(sample_logs)} 条 -> {DPO_SAMPLES_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())