#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
```
                工具调用专项检查（支撑 M2/M3：模型到底调没调工具）

```

================================================================================

一、 工具调用检查核心逻辑与流程

1. 样本挑选：pick_samples() 只取 tool_required=true 的验证集样本。
2. Prompt 注入：render_chat(..., tool_name=期望工具) 写入 <tools> 与 <tool_call> 约定。
3. 解析校验：tool_runtime.parse_tool_calls() 抽调用；validate_args() 对照 JSON Schema。
4. 汇总：调用率 / 工具名准确率 / 参数合法率。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准（M2）：加载训练后模型能正常生成
* 实现函数：main() 加载基座 + LoRA 并 generate

2. 验收标准（M3 延伸）：需要工具的场景真正发出工具调用
* 实现函数：pick_samples()、parse_tool_calls()、validate_args()
* 具体实现机制：stdout 打印“真正发出工具调用 x/n”，明细写入 jsonl。


# ================================================================================
三、 最终返回的输出

* data/processed/tool_call_check.jsonl：每条样本的期望工具、是否调用、参数是否合法、原文。
* stdout 汇总调用率 / 名称准确率 / 参数合法率。
* main() 无工具样本时返回 1，否则 0。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from jsonschema import Draft202012Validator
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import tool_runtime  # noqa: E402
BASE_MODEL_PATH = "E:/尚硅谷/software/model_qwen3_06B"
LORA_PATH = ROOT / "finetuned/sft_local_3060"
SCHEMA_PATH = ROOT / "data/v2/tool_schemas.json"
DATA_PATH = ROOT / "data/processed/sft_validation.jsonl"
SEED_DIR = ROOT / "data/v2/seeds/validation"
OUT_PATH = ROOT / "data/processed/tool_call_check.jsonl"

SYS_PROMPT = "你是由小鹏汽车打造的官方AI智能客服顾问「小P」。请以亲和、专业、严谨且富有科技感的语气为鹏友解答疑问，遵循分点解答并附带小P温馨提示。"

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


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


def load_tools() -> Dict[str, Dict[str, Any]]:
    tools = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))["tools"]
    return {t["name"]: t for t in tools}


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """从模型输出中解析 <tool_call> JSON 块（容忍代码块包裹）。"""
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


def validate_args(schema: Dict[str, Any], arguments: Any) -> Tuple[bool, str]:
    """对照工具注册表 JSON Schema 校验调用参数。"""
    if not isinstance(arguments, dict):
        return False, "arguments 不是 JSON 对象"
    try:
        Draft202012Validator(schema.get("parameters", {})).validate(arguments)
        return True, ""
    except Exception as e:  # noqa: BLE001
        msg = str(e).splitlines()[0] if str(e) else "参数校验失败"
        return False, msg


def pick_samples(records: List[Dict], seed_map: Dict, limit: int, seed_ids: List[str]) -> List[Dict]:
    """挑选 tool_required=true 的样本（带真实用户消息与期望工具名）。"""
    picked = []
    for rec in records:
        if seed_ids and rec.get("seed_id") not in seed_ids and rec.get("source_seed_id") not in seed_ids:
            continue
        seed = seed_map.get(rec.get("source_seed_id") or rec.get("seed_id"))
        if seed is None or seed.get("tool_required") is not True:
            continue
        user_msg = ""
        for m in rec.get("messages") or []:
            if m.get("role") in ("user", "human"):
                user_msg = m.get("content") or m.get("value") or ""
                break
        if not user_msg:
            for m in rec.get("conversations") or []:
                if m.get("from") in ("human", "user"):
                    user_msg = m.get("value") or m.get("content") or ""
                    break
        picked.append({
            "seed_id": rec.get("seed_id"),
            "source_seed_id": seed["seed_id"],
            "category": seed.get("category"),
            "subcategory": seed.get("subcategory"),
            "expected_tool": seed.get("tool_name"),
            "user_message": user_msg,
        })
        if seed_ids and len(picked) >= len(seed_ids):
            break
        if not seed_ids and limit > 0 and len(picked) >= limit:
            break
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description="检查模型是否真正调用工具")
    parser.add_argument("--model", default=BASE_MODEL_PATH, help="本地基座模型路径")
    parser.add_argument("--adapter", default=str(LORA_PATH), help="本地 LoRA adapter 路径")
    parser.add_argument("--no-adapter", action="store_true", help="只检查基座模型")
    parser.add_argument("--limit", type=int, default=3, help="检查前 N 条工具类样本（0=全部）")
    parser.add_argument("--offset", type=int, default=0, help="从第 N 条工具类样本开始")
    parser.add_argument("--seed", action="append", default=[], help="指定种子 seed_id（可多次），优先级高于 --limit")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="生成最大新 token 数")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    model_path = Path(args.model).expanduser()
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"本地模型目录不存在或缺少 config.json: {model_path}")
    adapter_path = Path(args.adapter).expanduser()
    if not args.no_adapter and not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"LoRA 目录不存在: {adapter_path}（如只检查基座请加 --no-adapter）")

    seed_map = load_seed_map()
    tools = load_tools()
    records = load_jsonl(DATA_PATH)[max(0, args.offset):]
    samples = pick_samples(records, seed_map, args.limit, args.seed)
    if not samples:
        print("[错误] 验证集中没有找到 tool_required=true 的样本", file=sys.stderr)
        return 1
    print(f"待检查样本: {len(samples)} 条（均为 tool_required=true）")

    print(f"加载模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    if not args.no_adapter:
        print(f"挂载 LoRA: {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()

    results: List[Dict[str, Any]] = []
    for i, s in enumerate(samples, 1):
        tool_name = s["expected_tool"]
        tool_schema = tools.get(tool_name)
        if tool_schema is None:
            print(f"  [{i}] 种子 {s['seed_id']} 期望工具 {tool_name} 不在注册表，跳过")
            continue

        messages = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": s["user_message"]}]
        prompt = tokenizer.apply_chat_template(messages, tools=[tool_schema], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False).strip()

        calls = parse_tool_calls(text)
        called = len(calls) > 0
        name_ok = bool(calls and calls[0]["name"] == tool_name)
        args_ok = False
        args_msg = ""
        if calls and calls[0]["name"] == tool_name and tool_schema is not None:
            args_ok, args_msg = validate_args(tool_schema, calls[0]["arguments"])

        row = {
            "seed_id": s["seed_id"],
            "category": s["category"],
            "subcategory": s["subcategory"],
            "expected_tool": tool_name,
            "tool_called": called,
            "called_tool": calls[0]["name"] if calls else None,
            "tool_name_match": name_ok,
            "args_valid": args_ok,
            "args_error": args_msg if not args_ok else None,
            "call_count": len(calls),
            "raw_output": text,
        }
        results.append(row)

        status = "调用正确" if (called and name_ok and args_ok) else \
                 ("调用但异常" if called else "未调用工具")
        print(f"\n=== [{i}] {s['seed_id']}（{s['category']}/{s['subcategory']}）===")
        print(f"期望工具: {tool_name} | 结果: {status} | 调用数: {len(calls)}")
        if calls:
            print(f"实际调用: {calls[0]['name']} | 工具名匹配: {name_ok} | 参数合法: {args_ok} {args_msg}")
        print(f"输出预览: {text[:220]!r}")

    n = len(results)
    called_n = sum(1 for r in results if r["tool_called"])
    name_ok_n = sum(1 for r in results if r["tool_name_match"])
    args_ok_n = sum(1 for r in results if r["args_valid"])

    print("\n================ 汇总 ================")
    print(f"样本数: {n}")
    print(f"真正发出工具调用: {called_n}/{n} ({called_n / n:.1%})" if n else "样本数: 0")
    if n:
        print(f"调用的工具名正确: {name_ok_n}/{n} ({name_ok_n / n:.1%})")
        print(f"参数通过 JSON Schema 校验: {args_ok_n}/{n} ({args_ok_n / n:.1%})")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n明细已写入: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
