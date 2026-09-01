#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
```
                工具调用运行时：schema / 渲染 / 解析（支撑 M1/M3/M4/M6）

```

================================================================================

一、 工具调用核心逻辑与流程

1. 工具注册表加载：
* load_tool_map() / get_tool() 读取 data/v2/tool_schemas.json，缓存 name -> schema。

2. 训练侧序列化：
* tools_payload() / tools_json() 把指定工具写成 LLaMA-Factory 需要的 tools 列；
* fill_tool_args() 按 JSON Schema required 填参；demo_tool_result() 生成“本地演示回包”。

3. 推理侧注入：
* qwen_tools_suffix() / attach_tools_to_system() 把 <tools> 说明书写入 system；
* render_chat() 优先走 tokenizer.apply_chat_template(tools=..., enable_thinking=False)。

4. 输出解析：
* parse_tool_calls() 抽取 <tool_call> JSON；has_expected_tool_call() 判断是否调用了期望工具。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准（M1）：tool_required=true 时不伪造真实系统结果
* 实现函数：demo_tool_result()、fill_tool_args()
* 具体实现机制：observation 明确标注 demo_fixture / “不是授权服务中心真实查询结果”。

2. 验收标准（M1/M2）：训练程序能读到工具轮次
* 实现函数：tools_json()、render_tool_call()
* 具体实现机制：ShareGPT 的 function_call 值为 {"name","arguments"}，tools 列为 schema JSON 数组。

3. 验收标准（M3/M6）：评测时模型有机会真正调工具
* 实现函数：render_chat()、attach_tools_to_system()
* 具体实现机制：Qwen3 chat template 只有拿到 tools 才会打印 <tool_call> 约定。

4. 验收标准（M4 报告 / 工具检查）：能判断“调没调工具”
* 实现函数：parse_tool_calls()、has_expected_tool_call()


# ================================================================================
三、 最终返回的输出

本模块无独立 CLI。被其他脚本 import 后返回：
* tools_json -> str（schema 数组）
* render_chat -> 已渲染 prompt 字符串
* parse_tool_calls -> [{"name","arguments"}, ...]
* fill_tool_args / demo_tool_result -> dict
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "data/v2/tool_schemas.json"

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

QWEN_TOOLS_SUFFIX = (
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
    "{tool_text}"
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
    '<tool_call></tool_call> XML tags:\n<tool_call>\n{{"name": <function-name>, '
    '"arguments": <args-json-object>}}\n</tool_call>'
)

SYS_PROMPT = (
    "你是由小鹏汽车打造的官方AI智能客服顾问「小P」。"
    "请以亲和、专业、严谨且富有科技感的语气为鹏友解答疑问，"
    "遵循分点解答并附带小P温馨提示。"
    "当需要查询车辆状态、预约、工单、质保、库存等实时信息时，必须先调用提供的工具；"
    "禁止编造系统查询结果或承诺已经办理成功。"
)


@lru_cache(maxsize=1)
def load_tool_map() -> dict[str, dict[str, Any]]:
    """name -> 工具 schema（name/description/parameters）。"""
    payload = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return {t["name"]: t for t in payload.get("tools") or []}


def get_tool(name: str | None) -> dict[str, Any] | None:
    if not name:
        return None
    return load_tool_map().get(name)


def tools_payload(names: list[str] | None = None) -> list[dict[str, Any]]:
    """供 chat template / LLaMA-Factory 使用的工具列表。"""
    table = load_tool_map()
    if not names:
        return list(table.values())
    out = []
    for name in names:
        item = table.get(name)
        if item:
            out.append(item)
    return out


def tools_json(names: list[str] | None = None) -> str:
    return json.dumps(tools_payload(names), ensure_ascii=False, separators=(",", ":"))


def qwen_tools_suffix(schemas: list[dict[str, Any]]) -> str:
    """与 Qwen3 tokenizer chat template 一致的工具说明书。"""
    if not schemas:
        return ""
    tool_text = "".join("\n" + json.dumps(t, ensure_ascii=False) for t in schemas)
    return QWEN_TOOLS_SUFFIX.format(tool_text=tool_text)


def attach_tools_to_system(messages: list[dict[str, Any]], tool_name: str | None) -> list[dict[str, Any]]:
    """把工具说明书追加进 system，供 evalscope 等无法透传 tools= 的路径使用。"""
    schema = get_tool(tool_name)
    if schema is None:
        return messages
    suffix = qwen_tools_suffix([schema])
    out: list[dict[str, Any]] = []
    done = False
    for msg in messages:
        if not done and msg.get("role") == "system":
            content = msg.get("content") or ""
            if "<tools>" not in content:
                content = content + suffix
            out.append({**msg, "content": content})
            done = True
        else:
            out.append(msg)
    if not done:
        out.insert(0, {"role": "system", "content": SYS_PROMPT + suffix})
    return out


def render_chat(tokenizer: Any, messages: list[dict[str, Any]], tool_name: str | None = None,
                add_generation_prompt: bool = True) -> str:
    """统一走 Qwen3 chat template；有工具时注入 tools 并关闭 think。"""
    schemas = tools_payload([tool_name]) if tool_name else None
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if schemas:
        try:
            return tokenizer.apply_chat_template(
                messages, tools=schemas, enable_thinking=False, **kwargs
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(messages, tools=schemas, **kwargs)
            except TypeError:
                messages = attach_tools_to_system(messages, tool_name)
    else:
        try:
            return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            pass
    return tokenizer.apply_chat_template(messages, **kwargs)


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """从模型输出解析 <tool_call> JSON。"""
    out: list[dict[str, Any]] = []
    for block in TOOL_CALL_RE.findall(text or ""):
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


def has_expected_tool_call(text: str, tool_name: str | None = None) -> bool:
    calls = parse_tool_calls(text)
    if not calls:
        return False
    if not tool_name:
        return True
    return any(c.get("name") == tool_name for c in calls)


def render_tool_call(name: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def _coerce(spec: dict[str, Any], value: Any) -> Any:
    typ = spec.get("type")
    if typ == "boolean":
        if isinstance(value, bool):
            return value
        return str(value).lower() in {"1", "true", "yes", "y"}
    if typ == "integer":
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0
    if typ == "number":
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
    if typ == "array":
        return value if isinstance(value, list) else [value]
    return str(value)


def fill_tool_args(tool_name: str, slots: dict[str, str], idx: int, seed: dict[str, Any] | None = None) -> dict[str, Any]:
    """按 JSON Schema required/properties 填参，避免 additionalProperties=false 校验失败。"""
    schema = get_tool(tool_name) or {}
    params = schema.get("parameters") or {}
    props: dict[str, Any] = params.get("properties") or {}
    required = list(params.get("required") or [])
    seed = seed or {}
    city = slots.get("city") or "广州"
    vehicle = slots.get("vehicle") or "小鹏G6"
    store = slots.get("store_name") or f"{city}小鹏官方授权服务中心"
    feature = slots.get("tech_feature") or "XNGP全场景智能辅助驾驶"
    channel = slots.get("channel") or "小鹏汽车App"
    date = ("2026-09-01", "2026-09-05", "2026-09-06", "2026-09-07",
            "2026-09-12", "2026-09-13", "2026-09-14", "2026-09-19")[idx % 8]
    summary = str(seed.get("user_goal") or seed.get("scenario") or "需要官方服务协助")[:80]
    topic = str(seed.get("subcategory") or seed.get("category") or "官方服务政策")
    defaults: dict[str, Any] = {
        "vehicle_id": f"VIN_{idx:06d}",
        "vehicle_model": vehicle,
        "city": city,
        "store_id": f"STORE_{idx:04d}",
        "preferred_date": date,
        "feature_name": feature,
        "address": f"{city}{store}",
        "issue_summary": summary,
        "contact_channel": channel,
        "followup_note": summary,
        "policy_topic": topic,
        "policy_type": topic,
        "topic": topic,
        "part_name": topic,
        "work_order_id": f"WO_{idx:06d}",
        "case_id": f"CASE_{idx:06d}",
        "part_order_id": f"PO_{idx:06d}",
        "policy_number": f"POL_{idx:06d}",
        "location": city,
        "region": city,
        "dealer_id": f"DLR_{city}",
        "service_type": topic,
        "campaign_code": f"CAMP_{idx:04d}",
        "charger_model": "S4",
        "phone_model": "iPhone",
        "capability": feature,
        "mileage": 12000,
        "approved": True,
        "consent": True,
        "channel": "app",
        "question": summary,
    }
    args: dict[str, Any] = {}
    keys = list(dict.fromkeys(required + [k for k in props if k in defaults]))
    for key in keys:
        if key not in props:
            continue
        if key not in required and key not in defaults:
            continue
        raw = defaults.get(key, f"demo_{key}_{idx}")
        args[key] = _coerce(props[key], raw)
    return args


def demo_tool_result(tool_name: str, arguments: dict[str, Any], slots: dict[str, str]) -> dict[str, Any]:
    """本地演示回包，明确不是真实业务系统结果。"""
    return {
        "status": "demo_fixture",
        "tool": tool_name,
        "echo": arguments,
        "vehicle": slots.get("vehicle"),
        "city": slots.get("city"),
        "note": "本地演示数据，不是授权服务中心真实查询结果",
    }
