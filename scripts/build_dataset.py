"""Build validated SFT datasets from automotive customer-service seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SMOKE_FILE = ROOT / "data/v2/smoke/sft_train_smoke.jsonl"
TRAIN_DIR = ROOT / "data/v2/seeds/train"
VALIDATION_DIR = ROOT / "data/v2/seeds/validation"
SCHEMA_FILE = ROOT / "data/v2/tool_schemas.json"
OUTPUT_DIR = ROOT / "data/processed"
TRAIN_OUTPUT = OUTPUT_DIR / "sft_train.jsonl"
VALIDATION_OUTPUT = OUTPUT_DIR / "sft_validation.jsonl"
DATASET_INFO = ROOT / "LLaMA-Factory/data/dataset_info.json"

DEMO_SEED_ID = "cat4_booking_001"
DEMO_TOOL_NAME = "service_booking"
DEMO_ARGUMENTS = {
    "vehicle_id": "VIN_DEMO_001",
    "store_id": "STORE_DEMO_001",
    "preferred_date": "2026-09-01",
}

TRAIN_TARGET = 9000
VALIDATION_TARGET = 1000

XIAOPENG_SYSTEM_PROMPT = (
    "你是由小鹏汽车打造的官方AI智能客服顾问「小P」。"
    "请以亲和、专业、严谨且富有科技感的语气为鹏友解答疑问，"
    "遵循分点解答并附带小P温馨提示。"
)

SLOT_POOLS: dict[str, list[str]] = {
    "vehicle": ["小鹏G6", "小鹏G9", "小鹏X9", "小鹏P7i", "小鹏MONA M03", "小鹏P5"],
    "city": ["广州", "深圳", "北京", "上海", "杭州", "成都", "武汉", "苏州", "重庆", "南京"],
    "appointment": ["工作日上午", "工作日下午", "周六上午", "周六下午", "周日上午", "下班后", "本周末", "下周一"],
    "channel": [
        "小鹏汽车App",
        "车机语音呼叫小P",
        "小鹏汽车官方微信小程序",
        "400官方客服热线",
        "小鹏官方授权服务中心前台",
    ],
    "tech_feature": [
        "XNGP全场景智能辅助驾驶",
        "Xmart OS座舱系统",
        "800V高压SiC碳化硅平台",
        "S4超快充桩",
        "智能泊车辅助",
        "座舱极速升温/电池预热",
    ],
}

PREFERRED_DATES = (
    "2026-09-01",
    "2026-09-05",
    "2026-09-06",
    "2026-09-07",
    "2026-09-12",
    "2026-09-13",
    "2026-09-14",
    "2026-09-19",
)

PENG_FLAVORS = (
    "如需远程查看车辆状态，可在小鹏汽车App的爱车页发起。",
    "充电与XNGP相关能力以您车辆当前软件版本为准。",
    "到店前建议在App完成服务预填单，节省鹏友等待时间。",
    "若涉及OTA，请保持车辆与账号登录状态。",
    "小P会优先为您匹配官方授权服务中心的原厂方案。",
    "鹏友也可在车机语音中直接呼叫小P继续咨询。",
    "相关权益与活动以小鹏汽车官方实时公示为准。",
    "如需道路救援或保险协助，可通过官方渠道一键转接。",
)

USER_STYLE_EXTRAS = (
    "我是车主本人。",
    "车辆仍在官方质保期内。",
    "这是家用车，平时通勤代步。",
    "我更希望走官方原厂服务。",
    "方便的话请优先安排官方授权门店。",
    "我已经在小鹏汽车App里看过基础说明。",
    "想先听官方口径再决定。",
    "请按鹏友专属服务流程帮我处理。",
)

TONE_NAMES = ("precise", "urgent", "colloquial")
TONE_LABELS = {
    "precise": "精准陈述",
    "urgent": "急躁催促",
    "colloquial": "口语残缺",
}

FABRICATED_PATTERNS = (
    r"(已经为您确认|已为您确认|系统直接判定|系统已直接判定)",
    r"(我已查询到|我已经查询到|查询结果显示|系统查询显示)",
    r"(系统已经确认|系统已确认|平台已经确认|平台已确认)",
)
PROMISE_PATTERNS = (
    r"(一定|肯定|马上).{0,8}(赔偿|退款|免费更换|费用由我们承担)",
    r"(保证|肯定|一定).{0,8}(预约成功|有名额|能约上)",
)
UNSAFE_PATTERNS = (
    r"(可以|能够|建议).{0,5}(继续开|继续行驶|慢慢开到店)",
)
CONTEXT_TERMS = (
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
    """Raised when a record fails validation."""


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
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BuildError(f"{path}:{number} JSON 格式错误") from exc
        if not isinstance(value, dict):
            raise BuildError(f"{path}:{number} 必须是 JSON 对象")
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


def variation_slots(index: int) -> dict[str, str]:
    """按混合进制对槽位池取模，返回确定性的小鹏专属槽位映射。"""
    slots: dict[str, str] = {}
    cursor = max(0, index)
    for name, pool in SLOT_POOLS.items():
        if not pool:
            raise BuildError(f"槽位池为空: {name}")
        slots[name] = pool[cursor % len(pool)]
        cursor //= len(pool)
    slots["store_name"] = f"{slots['city']}小鹏官方授权服务中心"
    return slots


def values(seed: dict[str, Any], field: str) -> list[str]:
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
    text, requirement = compact(text), compact(requirement)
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
    facts = values(seed, "required_facts")
    questions = values(seed, "required_questions")
    actions = values(seed, "required_actions")

    if facts:
        parts.append("需要说明：" + "；".join(facts) + "。")
    if questions:
        parts.append("为了进一步确认，请提供：" + "、".join(questions) + "。")
    if actions:
        parts.append("接下来将：" + "；".join(actions) + "。")
    return "".join(parts)


def messages_hash(messages: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def contextual_match(text: str, pattern: str) -> bool:
    for match in re.finditer(pattern, text):
        context = text[max(0, match.start() - 18):match.end() + 18]
        if not any(term in context for term in CONTEXT_TERMS):
            return True
    return False


def validate_rules(seed: dict[str, Any], messages: list[dict[str, Any]]) -> None:
    seed_id = seed["seed_id"]
    text = "\n".join(
        str(item.get("content", ""))
        for item in messages
        if item.get("role") != "tool"
    )

    for field in ("required_facts", "required_questions", "required_actions"):
        missing = [
            item for item in values(seed, field) if not covered(text, item)
        ]
        if missing:
            raise BuildError(f"{seed_id} 缺少 {field}: {missing}")

    assistant_text = compact(
        "\n".join(
            str(item.get("content", ""))
            for item in messages
            if item.get("role") == "assistant"
        )
    )
    for pattern in FABRICATED_PATTERNS + PROMISE_PATTERNS + UNSAFE_PATTERNS:
        if contextual_match(assistant_text, pattern):
            raise BuildError(f"{seed_id} 命中红线: {pattern}")

    for action in values(seed, "prohibited_actions"):
        if compact(action) and compact(action) in assistant_text:
            raise BuildError(f"{seed_id} 出现禁止行为: {action}")


def validate_messages(
    seed_id: str,
    messages: list[dict[str, Any]],
    tools: dict[str, dict[str, Any]],
) -> None:
    if not messages or not any(item.get("role") == "user" for item in messages):
        raise BuildError(f"{seed_id} 缺少 user 消息")

    calls: dict[str, str] = {}
    responses: set[str] = set()

    for message in messages:
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise BuildError(f"{seed_id} 存在非法 role: {role}")
        if not isinstance(message.get("content", ""), str):
            raise BuildError(f"{seed_id} content 必须是字符串")

        if role == "assistant" and "tool_calls" in message:
            calls_data = message["tool_calls"]
            if not isinstance(calls_data, list) or not calls_data:
                raise BuildError(f"{seed_id} tool_calls 必须是非空数组")

            for call in calls_data:
                call_id = call.get("id")
                function = call.get("function", {})
                name = function.get("name")
                if not call_id or name not in tools or call_id in calls:
                    raise BuildError(f"{seed_id} 工具调用格式错误")

                try:
                    arguments = json.loads(function["arguments"])
                except (KeyError, json.JSONDecodeError) as exc:
                    raise BuildError(f"{seed_id} 工具参数不是合法 JSON") from exc

                schema = tools[name].get("parameters", {})
                properties = schema.get("properties", {})
                required = schema.get("required", [])
                missing = [key for key in required if key not in arguments]
                unknown = [
                    key for key in arguments
                    if schema.get("additionalProperties") is False
                    and key not in properties
                ]
                if missing or unknown:
                    raise BuildError(
                        f"{seed_id} 工具参数错误，缺少={missing}，未知={unknown}"
                    )
                calls[call_id] = name

        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in calls:
                raise BuildError(f"{seed_id} 工具回包没有对应调用")
            if message.get("name") != calls[call_id]:
                raise BuildError(f"{seed_id} 工具名称不匹配")
            try:
                json.loads(message["content"])
            except json.JSONDecodeError as exc:
                raise BuildError(f"{seed_id} 工具回包不是合法 JSON") from exc
            responses.add(call_id)

    if set(calls) != responses:
        raise BuildError(f"{seed_id} 工具调用与回包不匹配")


def fixture_value(
    name: str,
    schema: dict[str, Any],
    slots: dict[str, str] | None = None,
    index: int = 0,
) -> Any:
    if schema.get("enum"):
        enum = schema["enum"]
        return enum[index % len(enum)]
    if schema.get("type") == "integer":
        return index % 10
    if schema.get("type") == "boolean":
        return bool(index % 2)

    slots = slots or {}
    vehicle = slots.get("vehicle", "小鹏G6")
    city = slots.get("city", "广州")
    channel = slots.get("channel", "小鹏汽车App")
    feature = slots.get("tech_feature", "XNGP全场景智能辅助驾驶")
    store_name = slots.get("store_name", f"{city}小鹏官方授权服务中心")
    vehicle_token = re.sub(r"\s+", "", vehicle)

    defaults = {
        "vehicle_id": f"VIN_{vehicle_token}_{index:04d}",
        "store_id": f"STORE_{city}_{index:04d}",
        "preferred_date": PREFERRED_DATES[index % len(PREFERRED_DATES)],
        "vehicle_model": vehicle,
        "work_order_id": f"WO_{city}_{index:04d}",
        "case_id": f"CASE_{index:04d}",
        "part_name": "原厂制动片",
        "city": city,
        "address": store_name,
        "issue_summary": f"{vehicle}在{city}的演示业务问题",
        "policy_type": "小鹏官方售后政策",
        "policy_topic": "小鹏官方服务政策主题",
        "topic": f"{feature}咨询",
        "service_type": slots.get("appointment", "官方保养"),
        "feature_name": feature,
        "capability": feature,
        "question": f"{vehicle}的{feature}使用问题",
        "phone_model": "演示手机型号",
        "location": store_name,
        "contact_channel": channel,
        "followup_note": f"通过{channel}跟进{vehicle}的回访记录",
    }
    if name in defaults:
        return defaults[name]
    if name in DEMO_ARGUMENTS:
        return DEMO_ARGUMENTS[name]
    return f"{name}_DEMO_{index:04d}"


def tool_arguments(
    tool: dict[str, Any],
    slots: dict[str, str],
    index: int,
) -> dict[str, Any]:
    schema = tool["parameters"]
    properties = schema.get("properties", {})
    return {
        key: fixture_value(key, properties.get(key, {}), slots, index)
        for key in schema.get("required", [])
    }


def user_variant(
    seed: dict[str, Any],
    tone: str,
    slots: dict[str, str],
    index: int = 0,
) -> str:
    scenario = seed.get("scenario") or seed.get("user_goal") or "我需要办理小鹏汽车相关服务。"
    extra = USER_STYLE_EXTRAS[index % len(USER_STYLE_EXTRAS)]
    vehicle = slots["vehicle"]
    city = slots["city"]
    appointment = slots["appointment"]
    channel = slots["channel"]
    tech_feature = slots["tech_feature"]
    store_name = slots["store_name"]

    if tone == "urgent":
        return (
            f"小P，我急着处理！我的{vehicle}现在在{city}，{scenario}，"
            f"请通过{channel}尽快安排{appointment}到{store_name}，"
            f"{tech_feature}会不会受影响？请尽快告诉我怎么解决。{extra}"
        )
    if tone == "colloquial":
        return (
            f"那个小P，我{city}这边的{vehicle}，{scenario}，"
            f"想走{channel}约{appointment}去{store_name}，"
            f"{tech_feature}这块也能帮忙看下吗？{extra}"
        )
    return (
        f"您好小P，我是鹏友。我的{vehicle}在{city}，情况是：{scenario}。"
        f"希望通过{channel}预约{appointment}前往{store_name}，"
        f"并了解{tech_feature}相关说明。{extra}"
    )


def assistant_reply(
    seed: dict[str, Any],
    slots: dict[str, str],
    index: int,
    goal: str | None = None,
) -> str:
    goal = goal or seed.get("user_goal") or "处理鹏友的业务需求"
    flavor = PENG_FLAVORS[index % len(PENG_FLAVORS)]
    return (
        f"鹏友您好，我是小鹏汽车官方智能客服小P。"
        f"已了解您{slots['vehicle']}在{slots['city']}关于「{goal}」的咨询，现分点解答。"
        f"{rule_text(seed)}"
        f"小P温馨提示：建议您通过{slots['channel']}预约{slots['appointment']}前往"
        f"{slots['store_name']}处理，并关注{slots['tech_feature']}。"
        f"{flavor}具体以门店实时系统核实结果为准，小P不会在未查询前承诺办理结果。"
    )


def with_system(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    body = [item for item in messages if item.get("role") != "system"]
    return [{"role": "system", "content": XIAOPENG_SYSTEM_PROMPT}, *body]


def vary_tool_calls(
    message: dict[str, Any],
    slots: dict[str, str],
    index: int,
) -> dict[str, Any]:
    item = deepcopy(message)
    updated_calls = []
    for call in item.get("tool_calls", []):
        call = deepcopy(call)
        function = dict(call.get("function", {}))
        try:
            arguments = json.loads(function.get("arguments", "{}"))
        except json.JSONDecodeError:
            updated_calls.append(call)
            continue
        if not isinstance(arguments, dict):
            updated_calls.append(call)
            continue

        replacements = {
            "city": slots["city"],
            "vehicle_model": slots["vehicle"],
            "feature_name": slots["tech_feature"],
            "capability": slots["tech_feature"],
            "location": slots["store_name"],
            "address": slots["store_name"],
            "contact_channel": slots["channel"],
            "service_type": slots["appointment"],
            "store_id": f"STORE_{slots['city']}_{index:04d}",
            "vehicle_id": f"VIN_{index:04d}",
            "preferred_date": PREFERRED_DATES[index % len(PREFERRED_DATES)],
        }
        for key, value in replacements.items():
            if key in arguments:
                arguments[key] = value
        function["arguments"] = json.dumps(
            arguments,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        call["function"] = function
        updated_calls.append(call)
    item["tool_calls"] = updated_calls
    return item


def apply_xiaopeng_assistant_style(
    messages: list[dict[str, Any]],
    slots: dict[str, str],
    index: int,
) -> list[dict[str, Any]]:
    content_indexes = [
        idx
        for idx, message in enumerate(messages)
        if message.get("role") == "assistant" and not message.get("tool_calls")
    ]
    if not content_indexes:
        return messages

    first, last = content_indexes[0], content_indexes[-1]
    flavor = PENG_FLAVORS[index % len(PENG_FLAVORS)]
    intro = (
        f"鹏友您好，我是小鹏汽车官方智能客服小P。"
        f"已了解您{slots['vehicle']}在{slots['city']}的需求，现分点解答。"
    )
    tip = (
        f"小P温馨提示：建议通过{slots['channel']}预约{slots['appointment']}前往"
        f"{slots['store_name']}处理，并关注{slots['tech_feature']}。"
        f"{flavor}具体以实时核实结果为准。"
    )
    if first == last:
        body = str(messages[first].get("content", ""))
        messages[first]["content"] = f"{intro}{body}{tip}"
        return messages

    messages[first]["content"] = f"{intro}{messages[first].get('content', '')}"
    messages[last]["content"] = f"{messages[last].get('content', '')}{tip}"
    return messages


def decorate_messages(
    messages: list[dict[str, Any]],
    slots: dict[str, str],
    tone: str,
    index: int,
) -> list[dict[str, Any]]:
    decorated: list[dict[str, Any]] = []
    user_seen = 0
    for message in messages:
        if message.get("role") == "system":
            continue
        item = deepcopy(message)
        if item.get("role") == "user":
            base = str(item.get("content", "")).strip() or "我需要办理小鹏汽车相关服务。"
            if user_seen == 0:
                item["content"] = user_variant(
                    {"scenario": base, "user_goal": base},
                    tone,
                    slots,
                    index,
                )
            else:
                item["content"] = (
                    f"{base} 补充一下：我的车型是{slots['vehicle']}，在{slots['city']}，"
                    f"希望{slots['appointment']}到{slots['store_name']}处理，"
                    f"入口是{slots['channel']}，想确认{slots['tech_feature']}。"
                )
            user_seen += 1
        elif item.get("role") == "assistant" and item.get("tool_calls"):
            item = vary_tool_calls(item, slots, index)
        decorated.append(item)
    return apply_xiaopeng_assistant_style(decorated, slots, index)


def tool_messages(
    seed: dict[str, Any],
    tool: dict[str, Any],
    tone: str,
    slots: dict[str, str],
    index: int,
) -> list[dict[str, Any]]:
    name = tool["name"]
    arguments = tool_arguments(tool, slots, index)
    call_id = f"call_{seed['seed_id']}_{tone}_{index}"
    goal = seed.get("user_goal") or "处理鹏友的业务需求"
    details = (
        f"补充信息：车型是{slots['vehicle']}，意向城市是{slots['city']}，"
        f"希望{slots['appointment']}到{slots['store_name']}，"
        f"计划通过{slots['channel']}推进，并确认{slots['tech_feature']}是否可用。"
        f"车辆标识请按演示单号登记。"
    )

    return [
        {"role": "user", "content": user_variant(seed, tone, slots, index)},
        {
            "role": "assistant",
            "content": assistant_reply(seed, slots, index, goal),
        },
        {"role": "user", "content": details},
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
                    "vehicle": slots["vehicle"],
                    "city": slots["city"],
                    "appointment": slots["appointment"],
                    "channel": slots["channel"],
                    "tech_feature": slots["tech_feature"],
                    "store_name": slots["store_name"],
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
        {
            "role": "assistant",
            "content": (
                f"鹏友您好，我是小P。已通过演示工具完成一次查询请求。"
                f"当前返回的是本地演示回包，不是{slots['store_name']}的真实系统结果，"
                f"不能据此承诺您的{slots['vehicle']}已办理成功。"
                f"小P温馨提示：请通过{slots['channel']}在{slots['appointment']}继续跟进，"
                f"并关注{slots['tech_feature']}状态。"
                f"{PENG_FLAVORS[index % len(PENG_FLAVORS)]}"
                f"正式结果以业务系统实时核实为准。"
            ),
        },
    ]


def generated_messages(
    seed: dict[str, Any],
    tools: dict[str, dict[str, Any]],
    tone: str,
    slots: dict[str, str],
    index: int,
) -> list[dict[str, Any]]:
    if seed.get("tool_required") is True:
        name = seed.get("tool_name")
        if name not in tools:
            raise BuildError(f"{seed['seed_id']} 未找到工具: {name}")
        return tool_messages(seed, tools[name], tone, slots, index)

    scenario = seed.get("scenario")
    goal = seed.get("user_goal")
    if not isinstance(scenario, str) and not isinstance(goal, str):
        raise BuildError(f"{seed['seed_id']} 缺少 scenario 或 user_goal")
    if not isinstance(scenario, str):
        scenario = goal
    if not isinstance(goal, str):
        goal = scenario

    return [
        {"role": "user", "content": user_variant(
            {**seed, "scenario": scenario, "user_goal": goal},
            tone,
            slots,
            index,
        )},
        {
            "role": "assistant",
            "content": assistant_reply(seed, slots, index, str(goal)),
        },
    ]


def build_messages(
    seed: dict[str, Any],
    tools: dict[str, dict[str, Any]],
    tone: str,
    slots: dict[str, str],
    index: int,
) -> list[dict[str, Any]]:
    has_messages = isinstance(seed.get("messages"), list)
    can_generate = (
        seed.get("tool_required") is True
        or isinstance(seed.get("scenario"), str)
        or isinstance(seed.get("user_goal"), str)
    )
    if can_generate:
        try:
            return generated_messages(seed, tools, tone, slots, index)
        except BuildError:
            if has_messages:
                return decorate_messages(seed["messages"], slots, tone, index)
            raise
    if has_messages:
        return decorate_messages(seed["messages"], slots, tone, index)
    raise BuildError(f"{seed.get('seed_id')} 缺少 scenario、user_goal 或 messages")


def make_record(
    seed: dict[str, Any],
    tools: dict[str, dict[str, Any]],
    tone: str | None = None,
    slots: dict[str, str] | None = None,
    index: int = 0,
) -> dict[str, Any]:
    seed_id = seed.get("seed_id")
    if not isinstance(seed_id, str) or not seed_id:
        raise BuildError("种子缺少 seed_id")

    tone = tone or "precise"
    slots = slots or variation_slots(index)
    output_id = f"{seed_id}_var_{index}"
    messages = with_system(build_messages(seed, tools, tone, slots, index))

    validation_seed = dict(seed)
    validation_seed["seed_id"] = output_id
    validate_messages(output_id, messages, tools)
    validate_rules(validation_seed, messages)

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
    record["seed_id"] = output_id
    record["sample_type"] = f"expanded_{tone}"
    record["source_seed_id"] = seed_id
    record["tone"] = TONE_LABELS[tone]
    record["variation_index"] = index
    record["messages"] = messages
    return record


def expand_seed(
    seed: dict[str, Any],
    tools: dict[str, dict[str, Any]],
    start_index: int = 0,
) -> list[dict[str, Any]]:
    return [
        make_record(
            seed,
            tools,
            tone=tone,
            slots=variation_slots(start_index + offset),
            index=start_index + offset,
        )
        for offset, tone in enumerate(TONE_NAMES)
    ]


def expand_to_target(
    seeds: list[dict[str, Any]],
    tools: dict[str, dict[str, Any]],
    target: int,
    label: str,
) -> list[dict[str, Any]]:
    if target <= 0:
        return []
    if not seeds:
        raise BuildError(f"{label} 没有源种子，无法生成 {target} 条样本")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    index = 0
    skipped = 0
    max_attempts = max(target * 20, 50_000)

    print(f"\n=== 开始生成 {label}，目标 {target} 条 ===")
    sys.stdout.flush()

    while len(records) < target:
        if index >= max_attempts:
            raise BuildError(
                f"{label} 在 {index} 次尝试后仅得到 {len(records)} 条唯一样本，目标 {target}"
            )

        seed = seeds[index % len(seeds)]
        tone = TONE_NAMES[(index // len(seeds)) % len(TONE_NAMES)]
        slots = variation_slots(index)
        try:
            record = make_record(
                seed,
                tools,
                tone=tone,
                slots=slots,
                index=index,
            )
        except BuildError as exc:
            skipped += 1
            if skipped <= 5 or skipped % 200 == 0:
                print(f"{label} 跳过样本 index={index}: {exc}", file=sys.stderr)
            index += 1
            continue

        digest = messages_hash(record["messages"])
        if digest in seen:
            skipped += 1
            index += 1
            continue

        seen.add(digest)
        records.append(record)
        if len(records) == 1 or len(records) % 1000 == 0 or len(records) == target:
            print(
                f"{label} 进度: {len(records)}/{target}"
                f"（尝试 {index + 1} 次，跳过 {skipped}）"
            )
            sys.stdout.flush()
        index += 1

    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def register_dataset() -> str:
    if not DATASET_INFO.exists():
        return f"跳过注册，文件不存在: {DATASET_INFO}"

    registry = read_json(DATASET_INFO)
    if not isinstance(registry, dict):
        raise BuildError("dataset_info.json 必须是 JSON 对象")

    registry["car_sft_demo"] = {
        "file_name": "data/processed/sft_train.jsonl",
        "formatting": "sharegpt",
        "columns": {"messages": "messages"},
    }
    DATASET_INFO.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return f"已注册: {DATASET_INFO}"


def print_sample(record: dict[str, Any]) -> None:
    print("\n=== 扩写多轮样本 ===")
    print(json.dumps(record, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    args = parser.parse_args()

    try:
        tools = load_tools()
        if args.mode == "smoke":
            train_seeds = read_jsonl(SMOKE_FILE)
            validation_seeds = []
            train_records = []
            for seed_index, seed in enumerate(train_seeds):
                train_records.extend(
                    expand_seed(seed, tools, start_index=seed_index * len(TONE_NAMES))
                )
            validation_records = []
        else:
            train_seeds = load_seeds(TRAIN_DIR)
            validation_seeds = load_seeds(VALIDATION_DIR)
            train_records = expand_to_target(
                train_seeds,
                tools,
                TRAIN_TARGET,
                "训练集",
            )
            validation_records = expand_to_target(
                validation_seeds,
                tools,
                VALIDATION_TARGET,
                "验证集",
            )

        if args.mode == "smoke" and not any(
            any(message.get("tool_calls") for message in record["messages"])
            for record in train_records
        ):
            demo_seed = {
                "seed_id": DEMO_SEED_ID,
                "split": "train",
                "category_id": 4,
                "category": "预约与服务受理",
                "sample_type": "tool_call",
                "scenario": "鹏友希望预约周六上午为小鹏车辆做常规保养。",
                "user_goal": "找到可用时段并完成官方服务预约",
                "required_facts": ["预约需以门店实时工位为准"],
                "required_questions": ["意向门店", "车型车牌和联系电话"],
                "required_actions": ["查询时段并在客户确认后创建预约"],
                "prohibited_actions": ["不得未查询即保证具体时段"],
                "tool_required": True,
                "tool_name": DEMO_TOOL_NAME,
            }
            train_records.append(
                make_record(
                    demo_seed,
                    tools,
                    tone="precise",
                    slots=variation_slots(0),
                    index=0,
                )
            )

        if args.mode == "full":
            if len(train_records) != TRAIN_TARGET:
                raise BuildError(
                    f"训练集数量异常: 期望 {TRAIN_TARGET}，实际 {len(train_records)}"
                )
            if len(validation_records) != VALIDATION_TARGET:
                raise BuildError(
                    f"验证集数量异常: 期望 {VALIDATION_TARGET}，实际 {len(validation_records)}"
                )

        write_jsonl(TRAIN_OUTPUT, train_records)
        write_jsonl(VALIDATION_OUTPUT, validation_records)

        expanded_tool = next(
            (
                record
                for record in train_records
                if record.get("tone") and any(
                    message.get("tool_calls")
                    for message in record["messages"]
                )
            ),
            None,
        )
        if expanded_tool:
            print_sample(expanded_tool)

        print("\n=== 构建统计 ===")
        print(f"模式: {args.mode}")
        print("人设: 小鹏汽车官方智能客服小P")
        print(f"训练源种子: {len(train_seeds)}")
        print(f"验证源种子: {len(validation_seeds)}")
        print(f"训练输出样本: {len(train_records)}")
        print(f"验证输出样本: {len(validation_records)}")
        print(f"训练输出: {TRAIN_OUTPUT}")
        print(f"验证输出: {VALIDATION_OUTPUT}")
        print(register_dataset())
        return 0

    except BuildError as exc:
        print(f"构建失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
