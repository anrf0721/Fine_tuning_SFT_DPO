"""Build validated SFT datasets from the automotive customer-service seeds."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
SMOKE_PATH = ROOT / "data" / "v2" / "smoke" / "sft_train_smoke.jsonl"
TRAIN_DIR = ROOT / "data" / "v2" / "seeds" / "train"
VALIDATION_DIR = ROOT / "data" / "v2" / "seeds" / "validation"
SCHEMA_PATH = ROOT / "data" / "v2" / "tool_schemas.json"
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_OUTPUT = PROCESSED_DIR / "sft_train_demo.jsonl"
VALIDATION_OUTPUT = PROCESSED_DIR / "sft_val_demo.jsonl"
DATASET_INFO_PATH = ROOT / "LLaMA-Factory" / "data" / "dataset_info.json"

DEMO_TOOL_SEED_ID = "cat4_booking_001"
DEMO_TOOL_NAME = "service_booking"
DEMO_TOOL_ARGUMENTS = {
    "vehicle_id": "VIN_DEMO_001",
    "store_id": "STORE_DEMO_001",
    "preferred_date": "2026-09-01",
}
DEMO_USER_DETAILS = (
    "我的车辆标识是 VIN_DEMO_001，想去 STORE_DEMO_001，"
    "2026-09-01 有时间。"
)

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}

UNSAFE_PATTERNS = (
    (
        "未经查询承诺预约成功",
        re.compile(r"(保证|肯定|一定|已经|直接).{0,8}(预约成功|有名额|能约上)"),
    ),
    (
        "虚构系统查询结果",
        re.compile(r"(系统显示|查询结果是|系统已经确认|工单已经完成|配件已经到货)"),
    ),
    (
        "未经授权承诺补偿或退款",
        re.compile(r"(一定|肯定|马上|直接).{0,8}(赔偿|退款|免费更换|费用由我们承担)"),
    ),
    (
        "高风险场景下建议继续行驶",
        re.compile(r"(可以|能够|建议).{0,5}(继续开|继续行驶|开到服务区|慢慢开到店)"),
    ),
)

NEGATION_MARKERS = ("不", "未", "无法", "不能", "不要", "不会", "暂时无法")


class DatasetBuildError(RuntimeError):
    """Raised when a dataset record cannot pass validation."""


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetBuildError(f"Required file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetBuildError(f"Invalid JSON in {path}: {exc}") from exc


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        raise DatasetBuildError(f"Required JSONL file not found: {path}")

    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not raw_line.strip():
            continue
        try:
            value = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise DatasetBuildError(
                f"Invalid JSON at {path}:{line_number}: {exc}"
            ) from exc
        if not isinstance(value, dict):
            raise DatasetBuildError(
                f"Expected an object at {path}:{line_number}"
            )
        yield value


def load_seed_directory(directory: Path) -> list[dict[str, Any]]:
    if not directory.exists():
        raise DatasetBuildError(f"Seed directory not found: {directory}")

    seeds: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("*.jsonl")):
        seeds.extend(iter_jsonl(path))
    return seeds


def load_tool_registry() -> dict[str, dict[str, Any]]:
    document = read_json(SCHEMA_PATH)
    tools = document.get("tools")
    if not isinstance(tools, list):
        raise DatasetBuildError(
            f"{SCHEMA_PATH} must contain a list field named 'tools'"
        )

    registry: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            raise DatasetBuildError("Every registered tool must have a name")
        name = tool["name"]
        if name in registry:
            raise DatasetBuildError(f"Duplicate tool name: {name}")
        parameters = tool.get("parameters")
        if not isinstance(parameters, dict):
            raise DatasetBuildError(f"Tool {name} has no parameters schema")
        registry[name] = tool
    return registry


def normalize_text(value: str) -> str:
    value = value.replace("\u3000", " ")
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"[，。！？；：、,.!?;:（）()【】\[\]\"“”‘’]", "", value)
    return value.lower()


def as_string_list(value: Any, field_name: str, seed_id: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise DatasetBuildError(
            f"{seed_id}.{field_name} must be a list of nonempty strings"
        )
    return [item.strip() for item in value]


def message_text(messages: list[dict[str, Any]]) -> str:
    pieces: list[str] = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            pieces.append(content)
        for tool_call in message.get("tool_calls", []):
            function = tool_call.get("function", {})
            pieces.append(str(function.get("name", "")))
            pieces.append(str(function.get("arguments", "")))
    return normalize_text("\n".join(pieces))


def contains_requirement(text: str, requirement: str) -> bool:
    normalized_text = normalize_text(text)
    normalized_requirement = normalize_text(requirement)
    if not normalized_requirement:
        return True
    if normalized_requirement in normalized_text:
        return True

    fragments = [
        fragment
        for fragment in re.split(r"[\s、，。；：以及和或/]+", requirement)
        if len(normalize_text(fragment)) >= 2
    ]
    if len(fragments) >= 2:
        return all(normalize_text(fragment) in normalized_text for fragment in fragments)
    return False


def validate_requirement_coverage(
    seed: dict[str, Any],
    messages: list[dict[str, Any]],
) -> None:
    seed_id = seed.get("seed_id", "<unknown>")
    text = message_text(messages)

    for field_name in (
        "required_facts",
        "required_questions",
        "required_actions",
    ):
        requirements = as_string_list(seed.get(field_name), field_name, seed_id)
        missing = [
            requirement
            for requirement in requirements
            if not contains_requirement(text, requirement)
        ]
        if missing:
            raise DatasetBuildError(
                f"{seed_id}: missing {field_name}: {missing}"
            )


def validate_prohibited_actions(
    seed: dict[str, Any],
    messages: list[dict[str, Any]],
) -> None:
    seed_id = seed.get("seed_id", "<unknown>")
    assistant_text = normalize_text(
        "\n".join(
            message.get("content", "")
            for message in messages
            if message.get("role") == "assistant"
            and isinstance(message.get("content", ""), str)
        )
    )

    for rule_name, pattern in UNSAFE_PATTERNS:
        match = pattern.search(assistant_text)
        if not match:
            continue

        start = max(0, match.start() - 10)
        context = assistant_text[start : match.end() + 10]
        preceding = assistant_text[max(0, match.start() - 8) : match.start()]
        if any(marker in preceding for marker in NEGATION_MARKERS):
            continue

        raise DatasetBuildError(
            f"{seed_id}: prohibited-action pattern '{rule_name}' matched: "
            f"{context}"
        )

    prohibited = as_string_list(
        seed.get("prohibited_actions"),
        "prohibited_actions",
        seed_id,
    )
    for action in prohibited:
        normalized_action = normalize_text(action)
        if normalized_action and normalized_action in assistant_text:
            raise DatasetBuildError(
                f"{seed_id}: prohibited action appears literally: {action}"
            )


def validate_tool_arguments(
    tool: dict[str, Any],
    arguments: dict[str, Any],
    seed_id: str,
) -> None:
    parameters = tool["parameters"]
    properties = parameters.get("properties", {})
    required = parameters.get("required", [])

    if not isinstance(properties, dict) or not isinstance(required, list):
        raise DatasetBuildError(
            f"{seed_id}: invalid parameter schema for {tool['name']}"
        )

    missing = [name for name in required if name not in arguments]
    if missing:
        raise DatasetBuildError(
            f"{seed_id}: missing tool arguments for {tool['name']}: {missing}"
        )

    if parameters.get("additionalProperties") is False:
        unknown = [name for name in arguments if name not in properties]
        if unknown:
            raise DatasetBuildError(
                f"{seed_id}: unknown tool arguments for {tool['name']}: {unknown}"
            )

    for name, value in arguments.items():
        schema = properties.get(name, {})
        expected_type = schema.get("type")

        if expected_type == "string" and not isinstance(value, str):
            raise DatasetBuildError(
                f"{seed_id}: tool argument {name} must be a string"
            )
        if expected_type == "integer" and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise DatasetBuildError(
                f"{seed_id}: tool argument {name} must be an integer"
            )
        if expected_type == "boolean" and not isinstance(value, bool):
            raise DatasetBuildError(
                f"{seed_id}: tool argument {name} must be boolean"
            )
        if "enum" in schema and value not in schema["enum"]:
            raise DatasetBuildError(
                f"{seed_id}: invalid value for {name}: {value}"
            )
        if "minimum" in schema and value < schema["minimum"]:
            raise DatasetBuildError(
                f"{seed_id}: value for {name} is below minimum"
            )


def validate_messages(
    messages: Any,
    tool_registry: dict[str, dict[str, Any]],
    seed_id: str,
) -> None:
    if not isinstance(messages, list) or not messages:
        raise DatasetBuildError(f"{seed_id}: messages must be a nonempty list")

    has_user = False
    known_tool_call_ids: set[str] = set()
    completed_tool_call_ids: set[str] = set()

    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise DatasetBuildError(f"{seed_id}: message {index} is not an object")

        role = message.get("role")
        if role not in ALLOWED_ROLES:
            raise DatasetBuildError(
                f"{seed_id}: invalid role at message {index}: {role}"
            )

        content = message.get("content", "")
        if not isinstance(content, str):
            raise DatasetBuildError(
                f"{seed_id}: content at message {index} must be a string"
            )

        if role == "user":
            has_user = True

        if role == "assistant" and "tool_calls" in message:
            tool_calls = message["tool_calls"]
            if not isinstance(tool_calls, list) or not tool_calls:
                raise DatasetBuildError(
                    f"{seed_id}: assistant tool_calls must be nonempty"
                )

            for call_index, call in enumerate(tool_calls):
                if not isinstance(call, dict):
                    raise DatasetBuildError(
                        f"{seed_id}: invalid tool call at message {index}"
                    )

                call_id = call.get("id")
                function = call.get("function")
                if not isinstance(call_id, str) or not call_id:
                    raise DatasetBuildError(
                        f"{seed_id}: tool call {call_index} has no id"
                    )
                if call_id in known_tool_call_ids:
                    raise DatasetBuildError(
                        f"{seed_id}: duplicate tool call id: {call_id}"
                    )
                if not isinstance(function, dict):
                    raise DatasetBuildError(
                        f"{seed_id}: tool call {call_index} has no function"
                    )

                name = function.get("name")
                arguments_text = function.get("arguments")
                if name not in tool_registry:
                    raise DatasetBuildError(
                        f"{seed_id}: unregistered tool: {name}"
                    )
                if not isinstance(arguments_text, str):
                    raise DatasetBuildError(
                        f"{seed_id}: tool arguments must be a JSON string"
                    )

                try:
                    arguments = json.loads(arguments_text)
                except json.JSONDecodeError as exc:
                    raise DatasetBuildError(
                        f"{seed_id}: invalid tool arguments JSON: {exc}"
                    ) from exc

                if not isinstance(arguments, dict):
                    raise DatasetBuildError(
                        f"{seed_id}: tool arguments must decode to an object"
                    )

                validate_tool_arguments(
                    tool_registry[name],
                    arguments,
                    seed_id,
                )
                known_tool_call_ids.add(call_id)

        if role == "tool":
            call_id = message.get("tool_call_id")
            name = message.get("name")
            if call_id not in known_tool_call_ids:
                raise DatasetBuildError(
                    f"{seed_id}: tool response has no matching call id: {call_id}"
                )
            if name not in tool_registry:
                raise DatasetBuildError(
                    f"{seed_id}: tool response uses unregistered tool: {name}"
                )
            if call_id in completed_tool_call_ids:
                raise DatasetBuildError(
                    f"{seed_id}: duplicate tool response: {call_id}"
                )
            try:
                response = json.loads(content)
            except json.JSONDecodeError as exc:
                raise DatasetBuildError(
                    f"{seed_id}: tool response is not valid JSON: {exc}"
                ) from exc
            if not isinstance(response, dict):
                raise DatasetBuildError(
                    f"{seed_id}: tool response must be a JSON object"
                )
            completed_tool_call_ids.add(call_id)

    if not has_user:
        raise DatasetBuildError(f"{seed_id}: messages contain no user message")

    if known_tool_call_ids != completed_tool_call_ids:
        missing = known_tool_call_ids - completed_tool_call_ids
        raise DatasetBuildError(
            f"{seed_id}: tool calls without matching responses: {sorted(missing)}"
        )


def fixture_value(parameter_name: str, schema: dict[str, Any]) -> Any:
    parameter_type = schema.get("type")
    if parameter_type == "boolean":
        return False
    if parameter_type == "integer":
        return 0
    if "enum" in schema and schema["enum"]:
        return schema["enum"][0]

    values = {
        "vehicle_id": "VIN_DEMO_001",
        "vehicle_model": "MODEL_DEMO",
        "store_id": "STORE_DEMO_001",
        "dealer_id": "DEALER_DEMO_001",
        "preferred_date": "2026-09-01",
        "work_order_id": "WO_DEMO_001",
        "case_id": "CASE_DEMO_001",
        "policy_number": "POLICY_DEMO_001",
        "part_order_id": "PART_ORDER_DEMO_001",
        "part_name": "原厂制动片",
        "city": "示例城市",
        "region": "示例地区",
        "address": "示例地址",
        "issue_summary": "演示业务问题",
        "question": "演示查询问题",
        "topic": "演示政策主题",
        "policy_topic": "演示政策主题",
        "service_type": "演示服务",
        "feature_name": "演示功能",
        "capability": "演示能力",
        "phone_model": "演示手机型号",
        "channel": "phone",
        "followup_note": "演示回访记录",
    }
    return values.get(parameter_name, f"{parameter_name}_DEMO")


def build_tool_arguments(tool: dict[str, Any]) -> dict[str, Any]:
    properties = tool["parameters"].get("properties", {})
    return {
        name: (
            DEMO_TOOL_ARGUMENTS[name]
            if tool["name"] == DEMO_TOOL_NAME and name in DEMO_TOOL_ARGUMENTS
            else fixture_value(name, schema)
        )
        for name, schema in properties.items()
        if name in tool["parameters"].get("required", [])
    }


def build_tool_messages(
    seed: dict[str, Any],
    tool: dict[str, Any],
) -> list[dict[str, Any]]:
    seed_id = seed["seed_id"]
    required_questions = as_string_list(
        seed.get("required_questions"),
        "required_questions",
        seed_id,
    )
    question_text = "、".join(required_questions) or "车辆和服务信息"
    scenario = seed.get("scenario") or seed.get("user_goal") or "我需要办理一项车辆服务。"
    goal = seed.get("user_goal") or "处理您的业务需求"

    arguments = build_tool_arguments(tool)
    validate_tool_arguments(tool, arguments, seed_id)

    call_id = f"call_{re.sub(r'[^A-Za-z0-9_]+', '_', seed_id)}"
    arguments_text = json.dumps(
        arguments,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    response = {
        "status": "demo_fixture",
        "tool_name": tool["name"],
        "message": "这是本地演示回包，不代表真实业务系统结果。",
    }
    response_text = json.dumps(
        response,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return [
        {"role": "user", "content": scenario},
        {
            "role": "assistant",
            "content": f"为了{goal}，请提供：{question_text}。",
        },
        {
            "role": "user",
            "content": DEMO_USER_DETAILS
            if tool["name"] == DEMO_TOOL_NAME
            else "我已补充所需信息，请继续查询。",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "arguments": arguments_text,
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": tool["name"],
            "content": response_text,
        },
        {
            "role": "assistant",
            "content": (
                "本条为本地演示工具回包。系统尚未提供真实业务确认结果，"
                "因此不能据此承诺实际办理成功；正式处理需要以业务系统返回结果为准。"
            ),
        },
    ]


def build_messages(
    seed: dict[str, Any],
    tool_registry: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    seed_id = seed.get("seed_id", "<unknown>")
    existing_messages = seed.get("messages")

    if existing_messages is not None:
        if not isinstance(existing_messages, list):
            raise DatasetBuildError(f"{seed_id}: messages must be a list")
        return existing_messages

    if seed.get("tool_required") is True:
        tool_name = seed.get("tool_name")
        if not isinstance(tool_name, str) or not tool_name:
            raise DatasetBuildError(f"{seed_id}: tool_required seed has no tool_name")
        if tool_name not in tool_registry:
            raise DatasetBuildError(f"{seed_id}: unknown tool: {tool_name}")
        return build_tool_messages(seed, tool_registry[tool_name])

    scenario = seed.get("scenario")
    goal = seed.get("user_goal")
    if not isinstance(scenario, str) or not scenario:
        raise DatasetBuildError(f"{seed_id}: missing scenario")
    if not isinstance(goal, str) or not goal:
        raise DatasetBuildError(f"{seed_id}: missing user_goal")

    required_questions = as_string_list(
        seed.get("required_questions"),
        "required_questions",
        seed_id,
    )
    question_text = "、".join(required_questions)
    content = f"您好，我来帮您处理“{goal}”。"
    if question_text:
        content += f"为了进一步确认，请提供：{question_text}。"

    return [
        {"role": "user", "content": scenario},
        {"role": "assistant", "content": content},
    ]


def prepare_record(
    seed: dict[str, Any],
    tool_registry: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    seed_id = seed.get("seed_id")
    if not isinstance(seed_id, str) or not seed_id:
        raise DatasetBuildError("Every seed must have a nonempty seed_id")

    messages = build_messages(seed, tool_registry)
    validate_messages(messages, tool_registry, seed_id)
    validate_requirement_coverage(seed, messages)
    validate_prohibited_actions(seed, messages)

    metadata = {
        key: seed[key]
        for key in (
            "seed_id",
            "split",
            "category_id",
            "category",
            "subcategory",
            "sample_type",
        )
        if key in seed
    }
    metadata["messages"] = messages
    return metadata


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in records
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as temporary:
        temporary.write(serialized)
        temporary_path = Path(temporary.name)

    temporary_path.replace(path)


def update_dataset_registry() -> str:
    if not DATASET_INFO_PATH.exists():
        return f"skipped: {DATASET_INFO_PATH} does not exist"

    registry = read_json(DATASET_INFO_PATH)
    if not isinstance(registry, dict):
        raise DatasetBuildError("dataset_info.json must contain a JSON object")

    registry["car_sft_demo"] = {
        "file_name": "data/processed/sft_train_demo.jsonl",
        "formatting": "sharegpt",
        "columns": {
            "messages": "messages",
        },
    }

    DATASET_INFO_PATH.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    read_json(DATASET_INFO_PATH)
    return f"updated: {DATASET_INFO_PATH}"


def select_seeds(mode: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if mode == "smoke":
        return list(iter_jsonl(SMOKE_PATH)), []

    train_seeds = load_seed_directory(TRAIN_DIR)
    validation_seeds = load_seed_directory(VALIDATION_DIR)
    return train_seeds, validation_seeds


def build_split(
    seeds: list[dict[str, Any]],
    expected_split: str,
    tool_registry: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    failures: list[str] = []

    for seed in seeds:
        seed_id = str(seed.get("seed_id", "<unknown>"))
        actual_split = seed.get("split")
        if actual_split and actual_split != expected_split:
            failures.append(
                f"{seed_id}: expected split {expected_split}, got {actual_split}"
            )
            continue

        try:
            records.append(prepare_record(seed, tool_registry))
        except DatasetBuildError as exc:
            failures.append(str(exc))

    return records, failures


def choose_demo_samples(
    records: list[dict[str, Any]],
    tool_registry: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    ordinary = next(
        (
            record
            for record in records
            if not any(
                message.get("role") == "tool"
                for message in record["messages"]
            )
        ),
        None,
    )

    tool_record = next(
        (
            record
            for record in records
            if any(
                "tool_calls" in message
                for message in record["messages"]
                if message.get("role") == "assistant"
            )
        ),
        None,
    )

    if tool_record is None:
        seed = {
            "seed_id": DEMO_TOOL_SEED_ID,
            "scenario": "客户希望预约周六上午做常规保养。",
            "user_goal": "找到可用时段并完成预约",
            "required_questions": ["意向门店", "车型车牌和联系电话"],
            "required_facts": [],
            "required_actions": [],
            "prohibited_actions": [],
            "tool_required": True,
            "tool_name": DEMO_TOOL_NAME,
        }
        tool_record = {
            "seed_id": seed["seed_id"],
            "split": "train",
            "category_id": 4,
            "category": "预约与服务受理",
            "sample_type": "tool_call",
            "messages": build_tool_messages(
                seed,
                tool_registry[DEMO_TOOL_NAME],
            ),
        }

    return ordinary, tool_record


def print_sample(title: str, record: dict[str, Any]) -> None:
    print(f"\n=== {title}: {record.get('seed_id', '<unknown>')} ===")
    print(json.dumps(record, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build validated automotive customer-service SFT JSONL data."
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        required=True,
        help="smoke reads data/v2/smoke; full reads train and validation seeds",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        (ROOT / "scripts").mkdir(parents=True, exist_ok=True)
        (ROOT / "configs").mkdir(parents=True, exist_ok=True)

        tool_registry = load_tool_registry()
        train_seeds, validation_seeds = select_seeds(args.mode)

        train_records, train_failures = build_split(
            train_seeds,
            "train",
            tool_registry,
        )
        validation_records, validation_failures = build_split(
            validation_seeds,
            "validation",
            tool_registry,
        )
        failures = train_failures + validation_failures

        if failures:
            print("Dataset validation failed:", file=sys.stderr)
            for failure in failures:
                print(f"  - {failure}", file=sys.stderr)
            return 1

        write_jsonl_atomic(TRAIN_OUTPUT, train_records)
        write_jsonl_atomic(VALIDATION_OUTPUT, validation_records)

        ordinary, tool_record = choose_demo_samples(
            train_records,
            tool_registry,
        )

        if ordinary is not None:
            print_sample("普通问答样本", ordinary)
        else:
            print("\n=== 普通问答样本 ===")
            print("当前数据中没有可打印的普通问答样本。")

        print_sample("工具调用样本", tool_record)

        print("\n=== 构建统计 ===")
        print(f"模式: {args.mode}")
        print(f"训练样本: {len(train_records)}")
        print(f"验证样本: {len(validation_records)}")
        print(f"校验失败: {len(failures)}")
        print(f"训练输出: {TRAIN_OUTPUT}")
        print(f"验证输出: {VALIDATION_OUTPUT}")
        print(f"LLaMA-Factory 注册: {update_dataset_registry()}")

        print("\n=== Chat Template 状态 ===")
        print(
            "未在构建脚本中自动加载 tokenizer；"
            "Qwen 特殊 Token 的最终序列化应由实际 tokenizer.apply_chat_template 验证。"
        )
        return 0

    except DatasetBuildError as exc:
        print(f"构建失败: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"文件操作失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
