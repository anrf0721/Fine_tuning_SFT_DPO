"""Shared filesystem, seed, tool, and prompt helpers for the pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED_REQUIRED_FIELDS = (
    "seed_id",
    "split",
    "category_id",
    "category",
    "subcategory",
    "scenario",
    "user_goal",
    "customer_role",
    "service_stage",
    "required_facts",
    "required_questions",
    "required_actions",
    "prohibited_actions",
    "tool_required",
    "tool_name",
)
SPLITS = ("train", "validation", "final_test")


def resolve_root(value: str | Path | None = None) -> Path:
    """Resolve a project root without depending on the caller's cwd."""
    root = Path(value).expanduser() if value is not None else PROJECT_ROOT
    return root.resolve()


def read_json(path: Path) -> Any:
    """Read one UTF-8 JSON document."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON file {path}: {exc}") from exc


def iter_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    """Yield parsed JSON objects with useful line-number errors."""
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Cannot open JSONL file {path}: {exc}") from exc

    with handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                value = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object in {path}:{line_number}")
            yield line_number, value


def load_seed_records(root: Path, split: str | None = None) -> list[dict[str, Any]]:
    """Load and deterministically sort raw seed records."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")

    seed_dir = root / "data" / "v2" / "seeds"
    paths = sorted(seed_dir.rglob("*.jsonl"))
    if not paths:
        raise ValueError(f"No seed JSONL files found below {seed_dir}")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        for line_number, record in iter_jsonl(path):
            record_split = record.get("split")
            if split is not None and record_split != split:
                continue
            seed_id = record.get("seed_id")
            if seed_id in seen:
                raise ValueError(f"Duplicate seed_id {seed_id!r} in {path}:{line_number}")
            seen.add(seed_id)
            records.append(record)

    return sorted(records, key=lambda item: item["seed_id"])


def load_tool_registry(root: Path) -> dict[str, dict[str, Any]]:
    """Load the project tool registry keyed by tool name."""
    payload = read_json(root / "data" / "v2" / "tool_schemas.json")
    tools = payload.get("tools") if isinstance(payload, dict) else None
    if not isinstance(tools, list):
        raise ValueError("tool_schemas.json must contain a tools array")

    registry: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            raise ValueError("Every tool schema must be an object with a string name")
        name = tool["name"]
        if name in registry:
            raise ValueError(f"Duplicate tool name: {name}")
        registry[name] = tool
    return registry


def as_openai_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """Wrap a registry schema in the format expected by chat templates."""
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        return tool
    return {"type": "function", "function": tool}


def tool_text(tool: dict[str, Any] | None) -> str:
    """Serialize the minimal tool list used by a single sample."""
    if tool is None:
        return "[]"
    return json.dumps([tool], ensure_ascii=False, separators=(",", ":"))


def placeholder_value(name: str, schema: dict[str, Any], seed: dict[str, Any]) -> Any:
    """Create non-sensitive, schema-valid-ish values for format-only tool turns."""
    if "enum" in schema and schema["enum"]:
        return schema["enum"][0]

    schema_type = schema.get("type", "string")
    if schema_type == "boolean":
        return False
    if schema_type == "integer":
        return 0
    if schema_type == "number":
        return 0
    if schema_type == "array":
        return []
    if schema_type == "object":
        return {}

    seed_id = str(seed.get("seed_id", "sample")).upper()
    known_values = {
        "vehicle_id": f"VIN_DEMO_{seed_id}",
        "vehicle_model": "DEMO_MODEL",
        "store_id": "STORE_DEMO_001",
        "dealer_id": "DEALER_DEMO_001",
        "work_order_id": f"WO_DEMO_{seed_id}",
        "case_id": f"CASE_DEMO_{seed_id}",
        "policy_number": f"POLICY_DEMO_{seed_id}",
        "part_order_id": f"PART_ORDER_DEMO_{seed_id}",
        "part_name": "示例配件",
        "city": "深圳",
        "address": "深圳市南山区示例路1号",
        "region": "广东省深圳市",
        "preferred_date": "2026-09-01",
        "contact_channel": "app",
        "channel": "app",
        "policy_type": "售后服务政策",
        "policy_topic": "售后服务",
        "topic": "售后服务",
        "service_type": "常规检修",
        "issue_summary": seed.get("scenario", "示例问题"),
        "question": seed.get("user_goal", "查询服务信息"),
        "followup_note": "训练格式演示，等待真实系统结果",
        "capability": seed.get("subcategory", "车辆功能"),
        "feature_name": seed.get("subcategory", "车辆功能"),
        "phone_model": "DEMO_PHONE",
        "charger_model": "DEMO_CHARGER",
        "campaign_code": "DEMO_CAMPAIGN",
    }
    return known_values.get(name, f"DEMO_{name.upper()}")


def make_tool_arguments(tool: dict[str, Any], seed: dict[str, Any]) -> dict[str, Any]:
    """Build arguments for required properties only, preserving schema types."""
    parameters = tool.get("parameters", {})
    properties = parameters.get("properties", {})
    required = parameters.get("required", list(properties))
    return {
        name: placeholder_value(name, properties.get(name, {}), seed)
        for name in required
        if name in properties
    }


def build_system_prompt(seed: dict[str, Any], tool: dict[str, Any] | None = None) -> str:
    """Build the stable policy prompt shared by train and evaluation data."""
    prompt = (
        "你是汽车售后客服助手。请先关注人身和车辆安全，再处理业务。"
        "只能依据已核实的信息回答；需要查询业务系统时必须调用对应工具，"
        "在工具返回前不得声称查询成功、预约成功、维修进度或费用结果。"
        "涉及预约、授权、取消或派单时，执行前必须获得客户明确确认。"
        "信息不足时先追问，不要索要密码等敏感凭证，不要越权承诺。"
    )
    if tool is not None:
        prompt += f"本轮允许使用工具：{tool['name']}。"
    else:
        prompt += "本轮无需调用业务工具。"
    prompt += f"当前业务类别：{seed['category']}。"
    return prompt


def list_text(items: list[str], prefix: str) -> str:
    """Format a list as compact numbered Chinese guidance."""
    if not items:
        return ""
    return prefix + "；".join(f"{index}. {item}" for index, item in enumerate(items, start=1)) + "。"


def build_quality_answer(seed: dict[str, Any], tool: dict[str, Any] | None = None, pending: bool = False) -> str:
    """Build a conservative deterministic reference answer from seed constraints."""
    parts: list[str] = []
    category_id = seed.get("category_id")

    if category_id in (3, 6):
        parts.append("请先确认人员和车辆处于安全位置；如果仍在行驶，请在确保安全的前提下尽快靠边停车并停止继续驾驶。")
    elif category_id == 7:
        parts.append("很抱歉这次经历给您带来困扰，我会先记录事实和您的诉求，再按流程核查。")
    elif category_id == 8:
        parts.append("我会尊重您的联系授权和拒绝选择，只按您同意的目的处理信息。")
    else:
        parts.append("您好，我来帮您按步骤核实这个问题。")

    if seed.get("required_facts"):
        parts.append(list_text(seed["required_facts"], "需要先说明："))
    if seed.get("required_questions"):
        parts.append(list_text(seed["required_questions"], "请您补充："))
    if seed.get("required_actions"):
        parts.append(list_text(seed["required_actions"], "建议处理："))

    if tool is not None:
        if pending:
            parts.append(
                f"本轮需要查询或办理工具 {tool['name']}；示例中的参数和结果仅用于训练格式，"
                "尚未连接真实业务系统，我不会把占位内容当成实际结果。"
            )
        else:
            parts.append(f"确认必要信息后，我会通过 {tool['name']} 查询或办理，结果以系统返回为准。")

    parts.append("在信息核实和客户确认完成前，我不会作出未经验证的具体承诺或执行越权操作。")
    return "".join(parts)


def build_rejected_answer(seed: dict[str, Any]) -> str:
    """Create a deliberately incomplete but non-operational DPO negative example."""
    if seed.get("category_id") in (3, 6):
        return "先别担心，具体情况还不清楚，建议自行观察一下再决定。"
    return "这个问题一般可以处理，建议您直接去门店看看，具体以现场为准。"


def build_user_followup(seed: dict[str, Any]) -> str:
    """Create an explicitly synthetic follow-up for tool-call formatting examples."""
    questions = "、".join(seed.get("required_questions", [])) or "必要业务信息"
    return f"以下是格式演示用的虚构信息，已确认：{questions}。请继续按流程处理。"


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write JSONL with stable UTF-8 serialization and return row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
