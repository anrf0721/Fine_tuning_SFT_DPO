"""Run a no-download rule demo or optional local Transformers inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .pipeline_utils import (
        as_openai_tool,
        build_quality_answer,
        build_system_prompt,
        load_seed_records,
        load_tool_registry,
        make_tool_arguments,
        resolve_root,
    )
except ImportError:  # pragma: no cover - supports direct script execution
    from pipeline_utils import (  # type: ignore[no-redef]
        as_openai_tool,
        build_quality_answer,
        build_system_prompt,
        load_seed_records,
        load_tool_registry,
        make_tool_arguments,
        resolve_root,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--seed-id", default="cat4_booking_001")
    parser.add_argument("--split", choices=("train", "validation", "final_test"), default=None)
    parser.add_argument("--backend", choices=("rule", "transformers"), default="rule")
    parser.add_argument("--model-path", help="Local model directory for --backend transformers.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--json", dest="as_json", action="store_true")
    return parser.parse_args()


def find_seed(root: Path, seed_id: str, split: str | None) -> dict[str, Any]:
    records = load_seed_records(root, split)
    for seed in records:
        if seed.get("seed_id") == seed_id:
            return seed
    raise ValueError(f"Seed not found: {seed_id}")


def run_transformers(
    messages: list[dict[str, str]],
    tools: list[dict[str, Any]],
    model_path: str,
    max_new_tokens: int,
    allow_download: bool,
) -> str:
    """Generate with a local model only when the user explicitly requests it."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the local extra before using --backend transformers") from exc

    load_kwargs = {"trust_remote_code": True, "local_files_only": not allow_download}
    tokenizer = AutoTokenizer.from_pretrained(model_path, **load_kwargs)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", **load_kwargs)
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()

    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if tools:
        template_kwargs["tools"] = tools
    prompt = tokenizer.apply_chat_template(messages, **template_kwargs)
    inputs = tokenizer(prompt, return_tensors="pt")
    target_device = next(model.parameters()).device
    inputs = {key: value.to(target_device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main() -> int:
    args = parse_args()
    root = resolve_root(args.project_root)
    seed = find_seed(root, args.seed_id, args.split)
    registry = load_tool_registry(root)
    tool = registry.get(seed.get("tool_name")) if seed.get("tool_required") else None
    if seed.get("tool_required") and tool is None:
        raise ValueError(f"Tool schema not found: {seed.get('tool_name')}")

    messages = [
        {"role": "system", "content": build_system_prompt(seed, tool)},
        {"role": "user", "content": seed["scenario"]},
    ]
    tools = [as_openai_tool(tool)] if tool else []
    if args.backend == "transformers":
        if not args.model_path:
            raise ValueError("--model-path is required for --backend transformers")
        response = run_transformers(messages, tools, args.model_path, args.max_new_tokens, args.allow_download)
    else:
        response = build_quality_answer(seed, tool)

    result: dict[str, Any] = {
        "seed_id": seed["seed_id"],
        "category": seed["category"],
        "scenario": seed["scenario"],
        "backend": args.backend,
        "response": response,
        "tool_plan": None,
    }
    if tool:
        result["tool_plan"] = {
            "name": tool["name"],
            "arguments": make_tool_arguments(tool, seed),
            "executed": False,
            "reason": "Local demo never fabricates or executes a business-system result.",
        }

    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Seed: {result['seed_id']} | {result['category']}")
        print(f"User: {result['scenario']}")
        print("Assistant:")
        print(result["response"])
        if result["tool_plan"]:
            print("Tool plan (not executed):")
            print(json.dumps(result["tool_plan"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
