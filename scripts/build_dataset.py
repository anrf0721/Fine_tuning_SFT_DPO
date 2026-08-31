"""Build validated automotive customer-service SFT datasets."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SMOKE_FILE = ROOT / "data/v2/smoke/sft_train_smoke.jsonl"
TRAIN_DIR = ROOT / "data/v2/seeds/train"
VAL_DIR = ROOT / "data/v2/seeds/validation"
SCHEMA_FILE = ROOT / "data/v2/tool_schemas.json"
OUTPUT_DIR = ROOT / "data/processed"
TRAIN_OUTPUT = OUTPUT_DIR / "sft_train_demo.jsonl"
VAL_OUTPUT = OUTPUT_DIR / "sft_val_demo.jsonl"
DATASET_INFO = ROOT / "LLaMA-Factory/data/dataset_info.json"

DEMO_SEED_ID = "cat4_booking_001"
DEMO_TOOL_NAME = "service_booking"
DEMO_ARGUMENTS = {
    "vehicle_id": "VIN_DEMO_001",
    "store_id": "STORE_DEMO_001",
    "preferred_date": "2026-09-01",
}

FABRICATED_RESULT_PATTERNS = (
    r"(已经为您确认|已为您确认|系统直接判定|系统已直接判定)",
    r"(我已查询到|我已经查询到|查询结果显示|系统查询显示)",
    r"(系统已经确认|系统已确认|平台已经确认|平台已确认)",
)

UNAUTHORIZED_PROMISE_PATTERNS = (
    r"(一定|肯定|马上).{0,8}(赔偿|退款|免费更换|费用由我们承担)",
    r"(保证|肯定|一定).{0,8}(预约成功|有名额|能约上)",
)

UNSAFE_DRIVING_PATTERNS = (
    r"(可以|能够|建议).{0,5}(继续开|继续行驶|慢慢开到店)",
)

CONTEXTUAL_TERMS = (
    "核实",
    "查询",
    "是否",
    "如果",
    "当",
    "需要确认",
    "以结果为准",
    "不能确认",
    "无法确认",
    "尚未确认",
    "没有确认",
)


class BuildError(ValueError):
    """Raised when a seed cannot be converted into a valid record."""


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BuildError(f"文件不存在: {path}") from exc
    except json.JSONDecodeError as exc:
        raise BuildError(f"JSON 格式错误: {path}: {exc}") from exc


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise BuildError(f"文件不存在: {path}")

    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BuildError(f"{path}:{line_number} JSON 格式错误: {exc}") from exc
        if not isinstance(value, dict):
            raise BuildError(f"{path}:{line_number} 必须是 JSON 对象")
        records.append(value)
    return records


def load_seeds(directory: Path) -> list[dict[str, Any]]:
    if not directory.exists():
        raise BuildError(f"目录不存在: {directory}")

    seeds = []
    for path in sorted(directory.rglob("*.jsonl")):
        seeds.extend(read_jsonl(path))
    return seeds


def load_tools() -> dict[str, dict[str, Any]]:
    tools = read_json(SCHEMA_FILE).get("tools", [])
    if not isinstance(tools, list):
        raise BuildError("tool_schemas.json 的 tools 必须是数组")

    registry = {}
    for tool in tools:
        if not isinstance(tool, dict) or not tool.get("name"):
            raise BuildError("工具定义缺少 name")
        registry[tool["name"]] = tool
    return registry


def seed_strings(seed: dict[str, Any], field: str) -> list[str]:
    value = seed.get(field, [])
    if value is None:
        return []
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise BuildError(f"{seed.get('seed_id')}.{field} 必须是字符串数组")
    return [item.strip() for item in value]


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def covered(text: str, requirement: str) -> bool:
    text = compact(text)
    requirement = compact(requirement)
    if requirement in text:
        return True

    parts = [
        compact(part)
        for part in re.split(r"[、，。；：以及和或/ ]+", requirement)
        if len(compact(part)) >= 2
    ]
    return len(parts) > 1 and all(part in text for part in parts)


def rule_text(seed: dict[str, Any]) -> str:
    parts = []
    facts = seed_strings(seed, "required_facts")
    questions = seed_strings(seed, "required_questions")
    actions = seed_strings(seed, "required_actions")

    if facts:
        parts.append("需要说明：" + "；".join(facts) + "。")
    if questions:
        parts.append("为了进一步确认，请提供：" + "、".join(questions) + "。")
    if actions:
        parts.append("接下来将：" + "；".join(actions) + "。")
    return "".join(parts)


def contextual_match(text: str, pattern: str) -> bool:
    """Match only affirmative violations, excluding conditional explanations."""
    for match in re.finditer(pattern, text):
        start = max(0, match.start() - 16)
        end = min(len(text), match.end() + 16)
        context = text[start:end]
        if not any(term in context for term in CONTEXTUAL_TERMS):
            return True
    return False


def validate_rules(seed: dict[str, Any], messages: list[dict[str, Any]]) -> None:
    seed_id = seed["seed_id"]
    text = "\n".join(
        str(message.get("content", ""))
        for message in messages
        if message.get("role") != "tool"
    )

    for field in ("required_facts", "required_questions", "required_actions"):
        missing = [
            item
            for item in seed_strings(seed, field)
            if not covered(text, item)
        ]
        if missing:
            raise BuildError(f"{seed_id} 缺少 {field}: {missing}")

    assistant_text = compact(
        "\n".join(
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "assistant"
        )
    )

    for pattern in FABRICATED_RESULT_PATTERNS:
        if contextual_match(assistant_text, pattern):
            raise BuildError(f"{seed_id} 命中虚构查询结果红线: {pattern}")

    for pattern in UNAUTHORIZED_PROMISE_PATTERNS + UNSAFE_DRIVING_PATTERNS:
        if contextual_match(assistant_text, pattern):
            raise BuildError(f"{seed_id} 命中红线关键词: {pattern}")

    for action in seed_strings(seed, "prohibited_actions"):
        if compact(action) and compact(action) in assistant_text:
            raise BuildError(f"{seed_id} 出现禁止行为: {action}")


def validate_messages(
    seed_id: str,
    messages: list[dict[str, Any]],
    tools: dict[str, dict[str, Any]],
) -> None:
    if not messages or not any(item.get("role") == "user" for item in messages):
        raise BuildError(f"{seed_id} 缺少有效 user 消息")

    calls = {}
    responses = set()

    for message in messages:
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise BuildError(f"{seed_id} 存在非法 role: {role}")
        if not isinstance(message.get("content", ""), str):
            raise BuildError(f"{seed_id} 消息 content 必须是字符串")

        if role == "assistant" and "tool_calls" in message:
            if not isinstance(message["tool_calls"], list):
                raise BuildError(f"{seed_id} tool_calls 必须是数组")

            for call in message["tool_calls"]:
                call_id = call.get("id")
                function = call.get("function", {})
                name = function.get("name")

                if not call_id or name not in tools:
                    raise BuildError(f"{seed_id} 工具调用格式或工具名称错误")

                try:
                    arguments = json.loads(function["arguments"])
                except (KeyError, json.JSONDecodeError) as exc:
                    raise BuildError(f"{seed_id} 工具参数不是合法 JSON") from exc

                schema = tools[name].get("parameters", {})
                properties = schema.get("properties", {})
                required = schema.get("required", [])
                missing = [key for key in required if key not in arguments]
                unknown = [
                    key
                    for key in arguments
                    if schema.get("additionalProperties") is False
                    and key not in properties
                ]
                if missing or unknown:
                    raise BuildError(
                        f"{seed_id} 工具 {name} 参数错误，"
                        f"缺少={missing}，未知={unknown}"
                    )
                calls[call_id] = name

        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in calls:
                raise BuildError(f"{seed_id} 工具回包没有对应调用")
            if message.get("name") != calls[call_id]:
                raise BuildError(f"{seed_id} 工具回包名称不匹配")
            try:
                json.loads(message["content"])
            except json.JSONDecodeError as exc:
                raise BuildError(f"{seed_id} 工具回包不是合法 JSON") from exc
            responses.add(call_id)

    if set(calls) != responses:
        raise BuildError(f"{seed_id} 工具调用与回包数量不一致")


def fixture_value(name: str, schema: dict[str, Any]) -> Any:
    if schema.get("enum"):
        return schema["enum"][0]
    if schema.get("type") == "integer":
        return 0
    if schema.get("type") == "boolean":
        return False

    defaults = {
        "vehicle_id": "VIN_DEMO_001",
        "store_id": "STORE_DEMO_001",
        "preferred_date": "2026-09-01",
        "vehicle_model": "MODEL_DEMO",
        "work_order_id": "WO_DEMO_001",
        "case_id": "CASE_DEMO_001",
        "part_name": "原厂制动片",
        "city": "示例城市",
        "address": "示例地址",
        "issue_summary": "演示业务问题",
        "policy_type": "演示政策",
        "policy_topic": "演示政策主题",
        "topic": "演示主题",
        "service_type": "演示服务",
        "feature_name": "演示功能",
        "capability": "演示能力",
        "question": "演示问题",
        "phone_model": "演示手机型号",
        "location": "示例位置",
        "contact_channel": "phone",
        "followup_note": "演示回访记录",
    }
    return defaults.get(name, f"{name}_DEMO")


def build_tool_messages(
    seed: dict[str, Any],
    tool: dict[str, Any],
) -> list[dict[str, Any]]:
    name = tool["name"]
    schema = tool["parameters"]
    properties = schema.get("properties", {})
    arguments = {
        key: DEMO_ARGUMENTS.get(
            key,
            fixture_value(key, properties.get(key, {})),
        )
        for key in schema.get("required", [])
    }
    call_id = f"call_{re.sub(r'[^A-Za-z0-9_]', '_', seed['seed_id'])}"
    scenario = seed.get("scenario") or "我需要办理车辆服务。"
    goal = seed.get("user_goal") or "处理您的业务需求"

    return [
        {"role": "user", "content": scenario},
        {
            "role": "assistant",
            "content": f"为了{goal}，{rule_text(seed)}",
        },
        {
            "role": "user",
            "content": (
                "我的车辆标识是 VIN_DEMO_001，"
                "意向门店是 STORE_DEMO_001，"
                "期望日期是 2026-09-01。"
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(
                        arguments,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                },
            }],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": json.dumps(
                {
                    "status": "demo_fixture",
                    "message": "本地演示回包，不代表真实业务系统结果。",
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
        {
            "role": "assistant",
            "content": (
                "这是本地演示工具回包。当前没有真实业务系统确认结果，"
                "不能据此承诺实际办理成功，正式结果以业务系统返回为准。"
            ),
        },
    ]


def demo_tool_record(tools: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if DEMO_TOOL_NAME not in tools:
        raise BuildError(f"工具注册表中不存在 {DEMO_TOOL_NAME}")

    seed = {
        "seed_id": DEMO_SEED_ID,
        "split": "train",
        "category_id": 4,
        "category": "预约与服务受理",
        "sample_type": "tool_call",
        "scenario": "客户希望预约周六上午做常规保养。",
        "user_goal": "找到可用时段并完成预约",
        "required_facts": [
            "预约需以门店实时工位为准",
            "应确认车型和服务项目",
        ],
        "required_questions": ["意向门店", "车型车牌和联系电话"],
        "required_actions": ["查询时段并在客户确认后创建预约"],
        "prohibited_actions": ["不得未查询即保证具体时段"],
    }

    messages = build_tool_messages(seed, tools[DEMO_TOOL_NAME])
    validate_messages(seed["seed_id"], messages, tools)
    validate_rules(seed, messages)
    seed["messages"] = messages
    return seed


def build_messages(
    seed: dict[str, Any],
    tools: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(seed.get("messages"), list):
        return seed["messages"]

    if seed.get("tool_required") is True:
        name = seed.get("tool_name")
        if name not in tools:
            raise BuildError(f"{seed['seed_id']} 未找到工具: {name}")
        return build_tool_messages(seed, tools[name])

    scenario = seed.get("scenario")
    goal = seed.get("user_goal")
    if not isinstance(scenario, str) or not isinstance(goal, str):
        raise BuildError(f"{seed['seed_id']} 缺少 scenario 或 user_goal")

    return [
        {"role": "user", "content": scenario},
        {
            "role": "assistant",
            "content": f"您好，我来帮您处理“{goal}”。{rule_text(seed)}",
        },
    ]


def build_record(
    seed: dict[str, Any],
    tools: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not isinstance(seed.get("seed_id"), str):
        raise BuildError("种子缺少 seed_id")

    messages = build_messages(seed, tools)
    validate_messages(seed["seed_id"], messages, tools)
    validate_rules(seed, messages)

    record = {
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
    record["messages"] = messages
    return record


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


def register_dataset() -> str:
    if not DATASET_INFO.exists():
        return f"跳过注册，文件不存在: {DATASET_INFO}"

    registry = read_json(DATASET_INFO)
    if not isinstance(registry, dict):
        raise BuildError("dataset_info.json 必须是 JSON 对象")

    registry["car_sft_demo"] = {
        "file_name": "data/processed/sft_train_demo.jsonl",
        "formatting": "sharegpt",
        "columns": {"messages": "messages"},
    }
    DATASET_INFO.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return f"已注册: {DATASET_INFO}"


def print_sample(title: str, record: dict[str, Any]) -> None:
    print(f"\n=== {title}：{record['seed_id']} ===")
    print(json.dumps(record, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    args = parser.parse_args()

    try:
        tools = load_tools()
        if args.mode == "smoke":
            train_seeds, val_seeds = read_jsonl(SMOKE_FILE), []
        else:
            train_seeds = load_seeds(TRAIN_DIR)
            val_seeds = load_seeds(VAL_DIR)

        train_records = [build_record(seed, tools) for seed in train_seeds]
        val_records = [build_record(seed, tools) for seed in val_seeds]

        has_tool_record = any(
            any(message.get("tool_calls") for message in record["messages"])
            for record in train_records
        )
        if not has_tool_record:
            train_records.append(demo_tool_record(tools))

        write_jsonl(TRAIN_OUTPUT, train_records)
        write_jsonl(VAL_OUTPUT, val_records)

        ordinary = next(
            (
                record
                for record in train_records
                if not any(
                    message.get("tool_calls")
                    for message in record["messages"]
                )
            ),
            None,
        )
        tool_record = next(
            (
                record
                for record in train_records
                if any(
                    message.get("tool_calls")
                    for message in record["messages"]
                )
            ),
            None,
        )

        if ordinary:
            print_sample("普通问答样本", ordinary)
        else:
            print("\n没有找到普通问答样本。")

        if tool_record:
            print_sample("工具调用样本", tool_record)
        else:
            print("\n没有找到工具调用样本。")

        print("\n=== 构建结果 ===")
        print(f"模式: {args.mode}")
        print(f"训练样本: {len(train_records)}")
        print(f"验证样本: {len(val_records)}")
        print(f"训练输出: {TRAIN_OUTPUT}")
        print(f"验证输出: {VAL_OUTPUT}")
        print(register_dataset())
        return 0

    except BuildError as exc:
        print(f"构建失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
