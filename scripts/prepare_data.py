"""Build LLaMA-Factory-ready SFT, DPO, and final-test files from v2 seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .pipeline_utils import (
        SPLITS,
        as_openai_tool,
        build_quality_answer,
        build_rejected_answer,
        build_system_prompt,
        build_user_followup,
        load_seed_records,
        load_tool_registry,
        make_tool_arguments,
        resolve_root,
        tool_text,
        write_jsonl,
    )
except ImportError:  # pragma: no cover - supports `python scripts/prepare_data.py`
    from pipeline_utils import (  # type: ignore[no-redef]
        SPLITS,
        as_openai_tool,
        build_quality_answer,
        build_rejected_answer,
        build_system_prompt,
        build_user_followup,
        load_seed_records,
        load_tool_registry,
        make_tool_arguments,
        resolve_root,
        tool_text,
        write_jsonl,
    )


ROLE_TAGS = {
    "role_tag": "from",
    "content_tag": "value",
    "user_tag": "human",
    "assistant_tag": "gpt",
    "observation_tag": "observation",
    "function_tag": "function_call",
    "system_tag": "system",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=list(SPLITS),
        help="Raw seed splits to process.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit each split after deterministic seed sorting; useful for smoke runs.",
    )
    parser.add_argument(
        "--no-tool-turns",
        action="store_true",
        help="Do not add synthetic function_call/observation turns to tool-required SFT samples.",
    )
    return parser.parse_args()


def _sharegpt_message(role: str, content: str) -> dict[str, str]:
    return {"from": role, "value": content}


def build_sft_row(seed: dict[str, Any], registry: dict[str, dict[str, Any]], include_tool_turns: bool) -> dict[str, Any]:
    tool = registry.get(seed.get("tool_name")) if seed.get("tool_required") else None
    if seed.get("tool_required") and tool is None:
        raise ValueError(f"Missing tool schema for {seed.get('tool_name')!r} ({seed.get('seed_id')})")

    conversations: list[dict[str, str]] = [_sharegpt_message("human", seed["scenario"])]
    sample_type = "single_turn"
    if tool is not None and include_tool_turns:
        sample_type = "tool_turn"
        conversations.append(
            _sharegpt_message(
                "gpt",
                "为了按规范处理，我需要先确认必要信息；确认后再查询或办理，结果以业务系统返回为准。"
                + ("请您补充：" + "、".join(seed.get("required_questions", [])) + "。" if seed.get("required_questions") else ""),
            )
        )
        conversations.append(_sharegpt_message("human", build_user_followup(seed)))
        arguments = make_tool_arguments(tool, seed)
        call = {"name": tool["name"], "arguments": arguments}
        conversations.append(_sharegpt_message("function_call", json.dumps(call, ensure_ascii=False)))
        conversations.append(
            _sharegpt_message(
                "observation",
                json.dumps(
                    {
                        "status": "pending",
                        "message": "FORMAT_ONLY: real business result must come from the connected system.",
                    },
                    ensure_ascii=False,
                ),
            )
        )
        conversations.append(_sharegpt_message("gpt", build_quality_answer(seed, tool, pending=True)))
    else:
        conversations.append(_sharegpt_message("gpt", build_quality_answer(seed, tool)))

    row: dict[str, Any] = {
        "seed_id": seed["seed_id"],
        "category_id": seed["category_id"],
        "category": seed["category"],
        "sample_type": sample_type,
        "conversations": conversations,
        "system": build_system_prompt(seed, tool),
        "tools": tool_text(tool),
    }
    return row


def build_dpo_row(seed: dict[str, Any], registry: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tool = registry.get(seed.get("tool_name")) if seed.get("tool_required") else None
    if seed.get("tool_required") and tool is None:
        raise ValueError(f"Missing tool schema for {seed.get('tool_name')!r} ({seed.get('seed_id')})")
    row: dict[str, Any] = {
        "seed_id": seed["seed_id"],
        "category_id": seed["category_id"],
        "category": seed["category"],
        "pair_source": "synthetic_bootstrap_from_seed_constraints",
        "conversations": [_sharegpt_message("human", seed["scenario"])],
        "chosen": {"from": "gpt", "value": build_quality_answer(seed, tool)},
        "rejected": {"from": "gpt", "value": build_rejected_answer(seed)},
        "system": build_system_prompt(seed, tool),
        "tools": tool_text(tool),
    }
    return row


def build_eval_row(seed: dict[str, Any], registry: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tool = registry.get(seed.get("tool_name")) if seed.get("tool_required") else None
    if seed.get("tool_required") and tool is None:
        raise ValueError(f"Missing tool schema for {seed.get('tool_name')!r} ({seed.get('seed_id')})")
    messages = [
        {"role": "system", "content": build_system_prompt(seed, tool)},
        {"role": "user", "content": seed["scenario"]},
    ]
    return {
        "seed_id": seed["seed_id"],
        "category_id": seed["category_id"],
        "category": seed["category"],
        "messages": messages,
        "tools": [as_openai_tool(tool)] if tool is not None else [],
        "required_facts": seed["required_facts"],
        "required_questions": seed["required_questions"],
        "required_actions": seed["required_actions"],
        "prohibited_actions": seed["prohibited_actions"],
        "tool_required": seed["tool_required"],
        "tool_name": seed["tool_name"],
    }


def write_dataset_info(output_dir: Path) -> None:
    """Register generated files using LLaMA-Factory's ShareGPT reader."""
    common = {
        "formatting": "sharegpt",
        "columns": {"messages": "conversations", "system": "system", "tools": "tools"},
        "tags": ROLE_TAGS,
    }
    dataset_info = {
        "sft_train": {"file_name": "sft_train.jsonl", **common},
        "sft_validation": {"file_name": "sft_validation.jsonl", **common},
        "dpo_train": {
            "file_name": "dpo_train.jsonl",
            "formatting": "sharegpt",
            "ranking": True,
            "columns": {
                "messages": "conversations",
                "system": "system",
                "tools": "tools",
                "chosen": "chosen",
                "rejected": "rejected",
            },
            "tags": ROLE_TAGS,
        },
        "dpo_validation": {
            "file_name": "dpo_validation.jsonl",
            "formatting": "sharegpt",
            "ranking": True,
            "columns": {
                "messages": "conversations",
                "system": "system",
                "tools": "tools",
                "chosen": "chosen",
                "rejected": "rejected",
            },
            "tags": ROLE_TAGS,
        },
    }
    (output_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    root = resolve_root(args.project_root)
    output_dir = (args.output_dir or root / "data" / "processed").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    registry = load_tool_registry(root)

    all_rows: dict[str, list[dict[str, Any]]] = {}
    for split in args.splits:
        seeds = load_seed_records(root, split)
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("--limit must be positive")
            seeds = seeds[: args.limit]
        all_rows[split] = seeds

    counts: dict[str, int] = {}
    if "train" in all_rows:
        counts["sft_train"] = write_jsonl(
            output_dir / "sft_train.jsonl",
            (build_sft_row(seed, registry, not args.no_tool_turns) for seed in all_rows["train"]),
        )
        counts["dpo_train"] = write_jsonl(
            output_dir / "dpo_train.jsonl",
            (build_dpo_row(seed, registry) for seed in all_rows["train"]),
        )
    if "validation" in all_rows:
        counts["sft_validation"] = write_jsonl(
            output_dir / "sft_validation.jsonl",
            (build_sft_row(seed, registry, not args.no_tool_turns) for seed in all_rows["validation"]),
        )
        counts["dpo_validation"] = write_jsonl(
            output_dir / "dpo_validation.jsonl",
            (build_dpo_row(seed, registry) for seed in all_rows["validation"]),
        )
    if "final_test" in all_rows:
        counts["final_test_prompts"] = write_jsonl(
            output_dir / "final_test_prompts.jsonl",
            (build_eval_row(seed, registry) for seed in all_rows["final_test"]),
        )

    write_dataset_info(output_dir)
    summary = {
        "source": "data/v2/seeds",
        "output_dir": str(output_dir),
        "counts": counts,
        "tool_turns": not args.no_tool_turns,
        "note": "dpo_train is a transparent bootstrap pair; replace it with reviewed model preference pairs before production training.",
    }
    (output_dir / "prepare_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
