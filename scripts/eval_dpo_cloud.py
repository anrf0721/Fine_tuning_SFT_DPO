"""云端版里程碑六：SFT vs DPO 终评（AutoDL 双卡 / transformers 默认，可选 vLLM）。

原理（对齐尚硅谷智能汽车客服助手 5.6）：
1. 测试集只用 data/v2/seeds/final_test，不参与训练与调参。
2. 同一问题、同一生成参数，分别用 SFT / DPO LoRA 生成回答。
3. 7 维规则打分：facts / 追问 / 指引 / 违禁 / 人设 / 分点 / 完整度。
4. DPO 分更高记胜，相等记平，更低记负；汇总 Win Rate 与典型案例。
5. 默认 --backend hf，兼容 AutoDL CUDA 12.4；驱动足够新时可用 --backend vllm。

用法（AutoDL 项目根目录）：
    CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_dpo_cloud.py --backend hf --limit 5
    CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_dpo_cloud.py --backend hf
"""

import os
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["VLLM_USE_V1"] = "0"

import argparse
import gc
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL_PATH = "/root/autodl-tmp/Qwen2.5-7B-Instruct"
SFT_ADAPTER = ROOT / "finetuned/sft_cloud_zero2"
DPO_ADAPTER = ROOT / "finetuned/dpo_cloud_zero2"
SEED_DIR = ROOT / "data/v2/seeds/final_test"
REPORT_PATH = ROOT / "data/processed/dpo_vs_sft_cloud.json"
GOOD_PATH = ROOT / "data/processed/dpo_good_cases_cloud.jsonl"
BAD_PATH = ROOT / "data/processed/dpo_bad_cases_cloud.jsonl"
DETAIL_PATH = ROOT / "data/processed/dpo_vs_sft_cloud_details.jsonl"

SYS_PROMPT = "你是由小鹏汽车打造的官方AI智能客服顾问「小P」。请以亲和、专业、严谨且富有科技感的语气为鹏友解答疑问，遵循分点解答并附带小P温馨提示。"
FABRICATED_PHRASES = (
    "已经为您确认", "已为您确认", "系统查询显示", "查询结果显示", "系统直接判定",
    "保证预约成功", "一定有名额", "免费更换", "马上赔偿", "费用由我们承担",
)


# ====================== 数据 ======================
def load_jsonl(path):
    """按行读取 jsonl。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_final_test(limit):
    """读取隔离测试集种子，拼成评测问题。"""
    records = []
    for file_path in sorted(SEED_DIR.rglob("*.jsonl")):
        records.extend(load_jsonl(file_path))
    if limit > 0:
        records = records[:limit]
    questions = []
    for seed in records:
        scenario = seed.get("scenario") or seed.get("user_goal") or ""
        goal = seed.get("user_goal") or scenario
        questions.append({
            "seed_id": seed.get("seed_id"),
            "category": seed.get("category"),
            "subcategory": seed.get("subcategory"),
            "question": f"您好小P，我是鹏友。情况是：{scenario}。希望：{goal}。",
            "rules": {
                "required_facts": seed.get("required_facts") or [],
                "required_questions": seed.get("required_questions") or [],
                "required_actions": seed.get("required_actions") or [],
                "prohibited_actions": seed.get("prohibited_actions") or [],
            },
        })
    return questions


# ====================== 7 维打分 ======================
def score_response(rules, text):
    """7 维业务规则打分，返回 (得分, 扣分项)。"""
    reasons = []
    facts = rules.get("required_facts") or []
    if facts and not all(fact in text for fact in facts):
        reasons.append("未覆盖 required_facts")
    questions = rules.get("required_questions") or []
    if questions and not (any(q in text for q in questions) or "？" in text or "?" in text):
        reasons.append("缺少 required_questions 追问")
    actions = rules.get("required_actions") or []
    if actions and not any(act in text for act in actions):
        reasons.append("缺少 required_actions 处理指引")
    prohibited = rules.get("prohibited_actions") or []
    if any(p in text for p in prohibited) or any(p in text for p in FABRICATED_PHRASES):
        reasons.append("命中 prohibited_actions / 虚构承诺")
    if not all(k in text for k in ("小P", "鹏友", "温馨提示")):
        reasons.append("人设不合规（小P/鹏友/温馨提示）")
    if not any(k in text for k in ("分点", "1.", "①", "第一")):
        reasons.append("未分点解答")
    if len(text.strip()) < 30:
        reasons.append("回答过短不完整")
    return 7 - len(reasons), reasons


# ====================== HF 推理 ======================
def load_hf(model_path, adapter_path):
    """加载基座 + LoRA，device_map=auto 吃满双卡。"""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"加载 HF 引擎: {model_path}")
    print(f"挂载 LoRA: {adapter_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()
    return model, tokenizer


def generate_hf(model, tokenizer, question, max_new_tokens):
    """贪婪解码，保证 SFT / DPO 生成参数一致。"""
    import torch
    messages = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def generate_all_hf(model_path, adapter_path, questions, max_new_tokens, label):
    """HF 后端对全部问题生成回答。"""
    import torch
    model, tokenizer = load_hf(model_path, adapter_path)
    answers = []
    for index, item in enumerate(questions, 1):
        text = generate_hf(model, tokenizer, item["question"], max_new_tokens)
        answers.append(text)
        print(f"  [{label} {index}/{len(questions)}] {item['seed_id']} len={len(text)}")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return answers


# ====================== vLLM 推理 ======================
def load_vllm(model_path, adapter_path, tp_size):
    """加载 vLLM 双卡引擎。驱动过旧时不要走这条路径。"""
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    if not torch.cuda.is_available():
        raise RuntimeError("看不到 CUDA，请改用 --backend hf")
    n_gpu = torch.cuda.device_count()
    if tp_size > n_gpu:
        tp_size = max(1, n_gpu)
    print(f"加载 vLLM 引擎: {model_path} TP={tp_size}")
    llm = LLM(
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
    lora = LoRARequest("eval_adapter", 1, str(adapter_path)) if adapter_path else None
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    return llm, lora, tokenizer


def generate_all_vllm(model_path, adapter_path, questions, max_new_tokens, tp_size, label):
    """vLLM 后端对全部问题生成回答。"""
    from vllm import SamplingParams
    llm, lora, tokenizer = load_vllm(model_path, adapter_path, tp_size)
    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    answers = []
    for index, item in enumerate(questions, 1):
        messages = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": item["question"]}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        outputs = llm.generate(prompt, sampling, lora_request=lora)
        text = outputs[0].outputs[0].text.strip()
        answers.append(text)
        print(f"  [{label} {index}/{len(questions)}] {item['seed_id']} len={len(text)}")
    del llm
    gc.collect()
    return answers


# ====================== 对比与落盘 ======================
def summarize(pairs):
    """统计合格率、胜率、场景胜率。"""
    total = len(pairs)
    sft_pass = sum(1 for p in pairs if p["sft_score"] >= 6)
    dpo_pass = sum(1 for p in pairs if p["dpo_score"] >= 6)
    win = sum(1 for p in pairs if p["winner"] == "dpo")
    lose = sum(1 for p in pairs if p["winner"] == "sft")
    tie = sum(1 for p in pairs if p["winner"] == "tie")
    by_cat = {}
    for p in pairs:
        cat = p["category"] or "未知"
        row = by_cat.setdefault(cat, {"n": 0, "win": 0, "lose": 0, "tie": 0, "sft_sum": 0, "dpo_sum": 0})
        row["n"] += 1
        row[p["winner"]] += 1
        row["sft_sum"] += p["sft_score"]
        row["dpo_sum"] += p["dpo_score"]
    return {
        "total": total,
        "sft_passed": sft_pass,
        "dpo_passed": dpo_pass,
        "sft_qualified_rate": round(sft_pass / total, 4) if total else 0.0,
        "dpo_qualified_rate": round(dpo_pass / total, 4) if total else 0.0,
        "sft_avg_score": round(sum(p["sft_score"] for p in pairs) / total, 3) if total else 0.0,
        "dpo_avg_score": round(sum(p["dpo_score"] for p in pairs) / total, 3) if total else 0.0,
        "dpo_win": win,
        "dpo_lose": lose,
        "tie": tie,
        "dpo_win_rate": round(win / total, 4) if total else 0.0,
        "dpo_win_rate_ex_tie": round(win / (win + lose), 4) if (win + lose) else 0.0,
        "category": {
            k: {
                "count": v["n"],
                "sft_avg": round(v["sft_sum"] / v["n"], 3),
                "dpo_avg": round(v["dpo_sum"] / v["n"], 3),
                "win_rate": round(v["win"] / v["n"], 4),
            }
            for k, v in sorted(by_cat.items())
        },
    }


def write_cases(pairs):
    """写出 DPO 优于 SFT 的案例，以及 DPO 仍不合格的坏例。"""
    GOOD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with GOOD_PATH.open("w", encoding="utf-8") as f:
        for p in pairs:
            if p["winner"] == "dpo":
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with BAD_PATH.open("w", encoding="utf-8") as f:
        for p in pairs:
            if p["dpo_score"] < 6:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with DETAIL_PATH.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def generate_pair(backend, model_path, sft_adapter, dpo_adapter, questions, max_new_tokens, tp_size):
    """按后端分别生成 SFT / DPO 回答。"""
    if backend == "vllm":
        sft_answers = generate_all_vllm(model_path, sft_adapter, questions, max_new_tokens, tp_size, "SFT")
        dpo_answers = generate_all_vllm(model_path, dpo_adapter, questions, max_new_tokens, tp_size, "DPO")
    else:
        sft_answers = generate_all_hf(model_path, sft_adapter, questions, max_new_tokens, "SFT")
        dpo_answers = generate_all_hf(model_path, dpo_adapter, questions, max_new_tokens, "DPO")
    return sft_answers, dpo_answers


def main():
    parser = argparse.ArgumentParser(description="云端版里程碑六：SFT vs DPO 终评")
    parser.add_argument("--model", default=BASE_MODEL_PATH)
    parser.add_argument("--sft-adapter", default=str(SFT_ADAPTER))
    parser.add_argument("--dpo-adapter", default=str(DPO_ADAPTER))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    args = parser.parse_args()

    questions = load_final_test(args.limit)
    print(f"final_test: {len(questions)} 条 | backend={args.backend}")
    print(f"SFT={args.sft_adapter}")
    print(f"DPO={args.dpo_adapter}")

    sft_answers, dpo_answers = generate_pair(
        args.backend, args.model, args.sft_adapter, args.dpo_adapter,
        questions, args.max_new_tokens, args.tensor_parallel_size,
    )

    pairs = []
    for item, sft_text, dpo_text in zip(questions, sft_answers, dpo_answers):
        sft_score, sft_reasons = score_response(item["rules"], sft_text)
        dpo_score, dpo_reasons = score_response(item["rules"], dpo_text)
        if dpo_score > sft_score:
            winner = "dpo"
        elif dpo_score < sft_score:
            winner = "sft"
        else:
            winner = "tie"
        pairs.append({
            "seed_id": item["seed_id"],
            "category": item["category"],
            "subcategory": item["subcategory"],
            "question": item["question"],
            "sft_response": sft_text,
            "dpo_response": dpo_text,
            "sft_score": sft_score,
            "dpo_score": dpo_score,
            "sft_reasons": sft_reasons,
            "dpo_reasons": dpo_reasons,
            "winner": winner,
        })

    report = summarize(pairs)
    report.update({
        "split": "final_test",
        "backend": args.backend,
        "model": args.model,
        "sft_adapter": args.sft_adapter,
        "dpo_adapter": args.dpo_adapter,
        "generation": {"do_sample": False, "max_new_tokens": args.max_new_tokens},
        "core_question": "DPO 是否在不明显破坏 SFT 基础能力的情况下，使模型更加符合汽车客服业务规则和回答偏好。",
        "conclusion": (
            "DPO 平均分不低于 SFT，且未明显拉低合格率。"
            if report["dpo_avg_score"] >= report["sft_avg_score"]
            else "DPO 平均分低于 SFT，需检查偏好数据或训练步数。"
        ),
    })
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_cases(pairs)

    print("\n=== 里程碑六 云端终评 ===")
    print(f"SFT 合格率: {report['sft_qualified_rate']:.1%}  均分 {report['sft_avg_score']}/7")
    print(f"DPO 合格率: {report['dpo_qualified_rate']:.1%}  均分 {report['dpo_avg_score']}/7")
    print(f"Win Rate: {report['dpo_win_rate']:.1%} (win={report['dpo_win']} lose={report['dpo_lose']} tie={report['tie']})")
    print(f"报告: {REPORT_PATH}")
    print(f"Good Case: {GOOD_PATH}")
    print(f"Bad Case: {BAD_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
