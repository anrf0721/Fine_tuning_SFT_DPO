"""Validate raw v2 seeds and generated pipeline datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .pipeline_utils import (
        SEED_REQUIRED_FIELDS,
        SPLITS,
        iter_jsonl,
        load_seed_records,
        load_tool_registry,
        resolve_root,
    )
except ImportError:  # pragma: no cover - supports direct script execution
    from pipeline_utils import (  # type: ignore[no-redef]
        SEED_REQUIRED_FIELDS,
        SPLITS,
        iter_jsonl,
        load_seed_records,
        load_tool_registry,
        resolve_root,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--require-processed", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def add_error(report: dict[str, Any], message: str) -> None:
    report["errors"].append(message)


def add_warning(report: dict[str, Any], message: str) -> None:
    report["warnings"].append(message)


def validate_seed(seed: dict[str, Any], location: str, registry: dict[str, dict[str, Any]], report: dict[str, Any]) -> None:
    missing = [field for field in SEED_REQUIRED_FIELDS if field not in seed]
    if missing:
        add_error(report, f"{location}: missing fields {missing}")
        return
    if seed["split"] not in SPLITS:
        add_error(report, f"{location}: invalid split {seed['split']!r}")
    if not isinstance(seed["category_id"], int) or not 1 <= seed["category_id"] <= 8:
        add_error(report, f"{location}: category_id must be an integer from 1 to 8")
    for field in ("category", "subcategory", "scenario", "user_goal", "customer_role", "service_stage"):
        if not isinstance(seed[field], str) or not seed[field].strip():
            add_error(report, f"{location}: {field} must be a non-empty string")
    for field in ("required_facts", "required_questions", "required_actions", "prohibited_actions"):
        if not isinstance(seed[field], list) or not all(isinstance(item, str) and item.strip() for item in seed[field]):
            add_error(report, f"{location}: {field} must be a list of non-empty strings")
    if not isinstance(seed["tool_required"], bool):
        add_error(report, f"{location}: tool_required must be boolean")
    tool_name = seed["tool_name"]
    if seed["tool_required"] and (not isinstance(tool_name, str) or tool_name not in registry):
        add_error(report, f"{location}: required tool {tool_name!r} is not registered")
    if not seed["tool_required"] and tool_name is not None:
        add_warning(report, f"{location}: non-tool seed carries tool_name {tool_name!r}")


def validate_tool_registry(registry: dict[str, dict[str, Any]], report: dict[str, Any]) -> None:
    for name, tool in registry.items():
        parameters = tool.get("parameters")
        if not isinstance(tool.get("description"), str):
            add_error(report, f"tool {name}: description must be a string")
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            add_error(report, f"tool {name}: parameters must be an object schema")
            continue
        properties = parameters.get("properties", {})
        required = parameters.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            add_error(report, f"tool {name}: invalid properties/required fields")
            continue
        unknown_required = [item for item in required if item not in properties]
        if unknown_required:
            add_error(report, f"tool {name}: required fields not declared: {unknown_required}")
        if parameters.get("additionalProperties") is not False:
            add_warning(report, f"tool {name}: additionalProperties is not false")


def parse_tools(value: Any, location: str, registry: dict[str, dict[str, Any]], report: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            add_error(report, f"{location}: tools is not valid JSON: {exc.msg}")
            return []
    if not isinstance(value, list):
        add_error(report, f"{location}: tools must be a JSON list")
        return []
    for tool in value:
        candidate = tool
        if isinstance(tool, dict) and tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            candidate = tool["function"]
        if not isinstance(candidate, dict) or not isinstance(candidate.get("name"), str):
            add_error(report, f"{location}: malformed tool entry")
        elif candidate["name"] not in registry:
            add_error(report, f"{location}: unknown tool {candidate['name']!r}")
    return value


def validate_conversations(
    conversations: Any,
    location: str,
    report: dict[str, Any],
    expect_answer: bool = True,
) -> None:
    if not isinstance(conversations, list) or not conversations:
        add_error(report, f"{location}: conversations must be a non-empty list")
        return
    for index, message in enumerate(conversations):
        if not isinstance(message, dict) or not isinstance(message.get("from"), str):
            add_error(report, f"{location}[{index}]: malformed message")
            continue
        if not isinstance(message.get("value"), str):
            add_error(report, f"{location}[{index}]: value must be a string")
        role = message["from"]
        expected = {"human", "observation"} if index % 2 == 0 else {"gpt", "function_call"}
        if role not in expected:
            add_error(report, f"{location}[{index}]: role {role!r} breaks ShareGPT alternation")
    if expect_answer and conversations[-1].get("from") not in {"gpt", "function_call"}:
        add_error(report, f"{location}: conversation must end with an assistant-side message")


def validate_function_calls(
    conversations: list[dict[str, Any]],
    seed_id: str,
    registry: dict[str, dict[str, Any]],
    report: dict[str, Any],
) -> None:
    for message in conversations:
        if message.get("from") != "function_call":
            continue
        try:
            call = json.loads(message.get("value", ""))
        except json.JSONDecodeError as exc:
            add_error(report, f"{seed_id}: function_call is invalid JSON: {exc.msg}")
            continue
        name = call.get("name")
        arguments = call.get("arguments")
        if name not in registry or not isinstance(arguments, dict):
            add_error(report, f"{seed_id}: malformed function_call {call!r}")
            continue
        schema = registry[name].get("parameters", {})
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        missing = [field for field in required if field not in arguments]
        unknown = [field for field in arguments if field not in properties]
        if missing or unknown:
            add_error(report, f"{seed_id}: tool {name} arguments missing={missing}, unknown={unknown}")


def validate_processed_file(
    path: Path,
    kind: str,
    registry: dict[str, dict[str, Any]],
    report: dict[str, Any],
) -> list[str]:
    ids: list[str] = []
    try:
        rows = list(iter_jsonl(path))
    except ValueError as exc:
        add_error(report, str(exc))
        return ids
    for line_number, row in rows:
        location = f"{path.name}:{line_number}"
        seed_id = row.get("seed_id")
        if not isinstance(seed_id, str):
            add_error(report, f"{location}: missing seed_id")
        else:
            ids.append(seed_id)
        parse_tools(row.get("tools", "[]"), location, registry, report)
        if kind in {"sft", "dpo"}:
            conversations = row.get("conversations")
            validate_conversations(conversations, location, report, expect_answer=kind == "sft")
            if isinstance(conversations, list):
                validate_function_calls(conversations, str(seed_id), registry, report)
        if kind == "dpo":
            for field in ("chosen", "rejected"):
                value = row.get(field)
                if not isinstance(value, dict) or value.get("from") != "gpt" or not isinstance(value.get("value"), str):
                    add_error(report, f"{location}: {field} must be a gpt message object")
            chosen = row.get("chosen")
            rejected = row.get("rejected")
            if isinstance(chosen, dict) and isinstance(rejected, dict) and chosen.get("value") == rejected.get("value"):
                add_error(report, f"{location}: chosen and rejected are identical")
        if kind == "eval":
            messages = row.get("messages")
            if (
                not isinstance(messages, list)
                or not messages
                or not isinstance(messages[-1], dict)
                or messages[-1].get("role") != "user"
            ):
                add_error(report, f"{location}: eval messages must end with a user message")
    report["processed_counts"][path.name] = len(rows)
    return ids


def main() -> int:
    args = parse_args()
    root = resolve_root(args.project_root)
    processed = (args.processed_dir or root / "data" / "processed").resolve()
    report: dict[str, Any] = {
        "root": str(root),
        "errors": [],
        "warnings": [],
        "raw_counts": {},
        "processed_counts": {},
    }

    try:
        registry = load_tool_registry(root)
    except ValueError as exc:
        add_error(report, str(exc))
        registry = {}
    report["tool_count"] = len(registry)
    validate_tool_registry(registry, report)

    raw_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        try:
            seeds = load_seed_records(root, split)
        except ValueError as exc:
            add_error(report, f"raw {split}: {exc}")
            seeds = []
        raw_by_split[split] = seeds
        report["raw_counts"][split] = len(seeds)
        for seed in seeds:
            validate_seed(seed, f"raw:{seed.get('seed_id', '<unknown>')}", registry, report)

        manifest_path = root / "data" / "v2" / "manifests" / f"{split}_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = manifest.get("target_seed_count")
            if expected != len(seeds):
                add_error(report, f"{manifest_path.name}: expected {expected} seeds, found {len(seeds)}")
            manifest_ids = set(manifest.get("seed_ids", []))
            actual_ids = {seed.get("seed_id") for seed in seeds}
            if manifest_ids != actual_ids:
                add_error(report, f"{manifest_path.name}: seed_ids differ from raw {split}")
        except (OSError, json.JSONDecodeError) as exc:
            add_error(report, f"{manifest_path}: {exc}")

    if not processed.exists():
        add_warning(report, f"processed directory does not exist: {processed}")
    else:
        files = {
            "sft_train.jsonl": "sft",
            "sft_validation.jsonl": "sft",
            "dpo_train.jsonl": "dpo",
            "dpo_validation.jsonl": "dpo",
            "final_test_prompts.jsonl": "eval",
        }
        processed_ids: dict[str, list[str]] = {}
        for filename, kind in files.items():
            path = processed / filename
            if not path.exists():
                message = f"missing generated file: {path}"
                if args.require_processed:
                    add_error(report, message)
                else:
                    add_warning(report, message)
                continue
            processed_ids[filename] = validate_processed_file(path, kind, registry, report)

        train_ids = {seed["seed_id"] for seed in raw_by_split["train"]}
        validation_ids = {seed["seed_id"] for seed in raw_by_split["validation"]}
        final_ids = {seed["seed_id"] for seed in raw_by_split["final_test"]}
        for filename, expected_ids in (
            ("sft_train.jsonl", train_ids),
            ("dpo_train.jsonl", train_ids),
            ("sft_validation.jsonl", validation_ids),
            ("dpo_validation.jsonl", validation_ids),
            ("final_test_prompts.jsonl", final_ids),
        ):
            if filename not in processed_ids:
                continue
            actual = set(processed_ids[filename])
            unexpected = actual - expected_ids
            if unexpected:
                add_error(report, f"{filename}: contains IDs outside its split: {sorted(unexpected)[:5]}")
            if filename != "final_test_prompts.jsonl" and actual & final_ids:
                add_error(report, f"{filename}: final_test leakage detected")

    if args.report is not None:
        report_path = args.report.resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
