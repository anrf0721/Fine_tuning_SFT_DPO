"""Minimal SFT dataset builder for 小鹏汽车官方智能客服「小P」。

目标：
- 训练集精确 9000 条，验证集精确 1000 条
- 保留小P人设、SLOT_POOLS、variation_slots、precise/urgent/colloquial 三种语气
- 彻底移除所有规则校验、正则红线、覆盖度检查
- 工具调用仅生成基础可用结构
- argparse --mode 支持 default="full" + nargs="?"
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data/v2/seeds/train"
VALIDATION_DIR = ROOT / "data/v2/seeds/validation"
OUTPUT_DIR = ROOT / "data/processed"
TRAIN_OUTPUT = OUTPUT_DIR / "sft_train.jsonl"
VALIDATION_OUTPUT = OUTPUT_DIR / "sft_validation.jsonl"
DATASET_INFO = ROOT / "LLaMA-Factory/data/dataset_info.json"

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
    "2026-09-01", "2026-09-05", "2026-09-06", "2026-09-07",
    "2026-09-12", "2026-09-13", "2026-09-14", "2026-09-19",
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


def variation_slots(index: int) -> dict[str, str]:
    """确定性槽位取模映射。"""
    slots: dict[str, str] = {}
    cursor = max(0, index)
    for name, pool in SLOT_POOLS.items():
        slots[name] = pool[cursor % len(pool)]
        cursor //= len(pool)
    slots["store_name"] = f"{slots['city']}小鹏官方授权服务中心"
    return slots


def messages_hash(messages: list[dict[str, Any]]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def user_variant(scenario: str, tone: str, slots: dict[str, str], index: int) -> str:
    vehicle = slots["vehicle"]
    city = slots["city"]
    appointment = slots["appointment"]
    channel = slots["channel"]
    tech = slots["tech_feature"]
    store = slots["store_name"]
    extra = USER_STYLE_EXTRAS[index % len(USER_STYLE_EXTRAS)]

    if tone == "urgent":
        return (
            f"小P，我急着处理！我的{vehicle}现在在{city}，{scenario}，"
            f"请通过{channel}尽快安排{appointment}到{store}，"
            f"{tech}会不会受影响？请尽快告诉我怎么解决。{extra}"
        )
    if tone == "colloquial":
        return (
            f"那个小P，我{city}这边的{vehicle}，{scenario}，"
            f"想走{channel}约{appointment}去{store}，"
            f"{tech}这块也能帮忙看下吗？{extra}"
        )
    return (
        f"您好小P，我是鹏友。我的{vehicle}在{city}，情况是：{scenario}。"
        f"希望通过{channel}预约{appointment}前往{store}，"
        f"并了解{tech}相关说明。{extra}"
    )


def assistant_reply(slots: dict[str, str], goal: str, index: int) -> str:
    flavor = PENG_FLAVORS[index % len(PENG_FLAVORS)]
    return (
        f"鹏友您好，我是小鹏汽车官方智能客服小P。"
        f"已了解您{slots['vehicle']}在{slots['city']}关于「{goal}」的咨询，现分点解答。"
        f"小P温馨提示：建议您通过{slots['channel']}预约{slots['appointment']}前往"
        f"{slots['store_name']}处理，并关注{slots['tech_feature']}。"
        f"{flavor}具体以门店实时系统核实结果为准。"
    )


def make_tool_args(tool_name: str, slots: dict[str, str], index: int) -> dict[str, Any]:
    """生成基础可用工具参数，不做 schema 校验。"""
    args: dict[str, Any] = {
        "vehicle_id": f"VIN_{slots['vehicle'].replace(' ', '')}_{index:04d}",
        "city": slots["city"],
    }
    if any(k in tool_name for k in ("booking", "service", "repair", "insurance", "rescue")):
        args.update({
            "store_id": f"STORE_{slots['city']}_{index:04d}",
            "preferred_date": PREFERRED_DATES[index % len(PREFERRED_DATES)],
        })
    if "policy" in tool_name or "warranty" in tool_name:
        args["vehicle_model"] = slots["vehicle"]
    if "feature" in tool_name or "vehicle" in tool_name:
        args["feature_name"] = slots["tech_feature"]
    return args


def build_tool_turns(seed: dict[str, Any], tone: str, slots: dict[str, str], index: int) -> list[dict[str, Any]]:
    tool_name = seed.get("tool_name") or "service_booking"
    args = make_tool_args(tool_name, slots, index)
    call_id = f"call_{seed.get('seed_id', 'seed')}_{tone}_{index}"
    scenario = seed.get("scenario") or seed.get("user_goal") or "需要办理小鹏汽车相关服务"
    goal = seed.get("user_goal") or scenario

    user_msg = user_variant(scenario, tone, slots, index)
    first_assistant = assistant_reply(slots, goal, index)

    tool_call_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
            },
        }],
    }

    tool_obs = {
        "role": "tool",
        "tool_call_id": call_id,
        "name": tool_name,
        "content": json.dumps(
            {
                "status": "demo_fixture",
                "message": "本地演示回包，不代表真实业务系统结果。",
                "vehicle": slots["vehicle"],
                "city": slots["city"],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    }

    final_assistant = (
        f"鹏友您好，我是小P。已通过演示工具完成一次查询请求。"
        f"当前返回的是本地演示回包，不是{slots['store_name']}的真实系统结果。"
        f"小P温馨提示：请通过{slots['channel']}在{slots['appointment']}继续跟进。"
        f"{PENG_FLAVORS[index % len(PENG_FLAVORS)]}"
    )

    return [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": first_assistant},
        tool_call_msg,
        tool_obs,
        {"role": "assistant", "content": final_assistant},
    ]


def build_plain_turns(seed: dict[str, Any], tone: str, slots: dict[str, str], index: int) -> list[dict[str, Any]]:
    scenario = seed.get("scenario") or seed.get("user_goal") or "需要办理小鹏汽车相关服务"
    goal = seed.get("user_goal") or scenario
    user_msg = user_variant(scenario, tone, slots, index)
    assistant_msg = assistant_reply(slots, goal, index)
    return [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ]


def build_messages(seed: dict[str, Any], tone: str, slots: dict[str, str], index: int) -> list[dict[str, Any]]:
    if seed.get("tool_required") is True:
        return build_tool_turns(seed, tone, slots, index)
    return build_plain_turns(seed, tone, slots, index)


def with_system(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    body = [m for m in messages if m.get("role") != "system"]
    return [{"role": "system", "content": XIAOPENG_SYSTEM_PROMPT}, *body]


def make_record(seed: dict[str, Any], tone: str, slots: dict[str, str], index: int) -> dict[str, Any]:
    seed_id = seed.get("seed_id", f"seed_{index}")
    output_id = f"{seed_id}_var_{index}"
    messages = with_system(build_messages(seed, tone, slots, index))

    record: dict[str, Any] = {
        "seed_id": output_id,
        "source_seed_id": seed_id,
        "category_id": seed.get("category_id"),
        "category": seed.get("category"),
        "subcategory": seed.get("subcategory"),
        "tone": TONE_LABELS.get(tone, tone),
        "variation_index": index,
        "messages": messages,
    }
    return record


def load_seeds(directory: Path) -> list[dict[str, Any]]:
    seeds: list[dict[str, Any]] = []
    if not directory.exists():
        return seeds
    for path in sorted(directory.rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    seeds.append(obj)
            except Exception:
                continue
    return seeds


def expand_to_target(seeds: list[dict[str, Any]], target: int, label: str) -> list[dict[str, Any]]:
    if target <= 0:
        return []
    if not seeds:
        # 没有种子时用内置最小种子兜底
        seeds = [{
            "seed_id": "fallback_seed",
            "scenario": "鹏友希望了解小鹏车辆保养与预约流程",
            "user_goal": "完成保养预约并确认服务时段",
            "tool_required": False,
        }]

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    idx = 0

    print(f"\n=== 开始生成 {label}，目标 {target} 条 ===")

    while len(records) < target:
        seed = seeds[idx % len(seeds)]
        tone = TONE_NAMES[(idx // len(seeds)) % len(TONE_NAMES)]
        slots = variation_slots(idx)
        record = make_record(seed, tone, slots, idx)
        h = messages_hash(record["messages"])
        if h not in seen:
            seen.add(h)
            records.append(record)
            if len(records) % 2000 == 0 or len(records) == target:
                print(f"{label} 进度: {len(records)}/{target}")
        idx += 1

    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )


def register_dataset() -> str:
    DATASET_INFO.parent.mkdir(parents=True, exist_ok=True)
    try:
        reg = json.loads(DATASET_INFO.read_text(encoding="utf-8"))
    except Exception:
        reg = {}
    if not isinstance(reg, dict):
        reg = {}
    reg["car_sft_demo"] = {
        "file_name": "data/processed/sft_train.jsonl",
        "formatting": "sharegpt",
        "columns": {"messages": "messages"},
    }
    DATASET_INFO.write_text(
        json.dumps(reg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return f"已注册: {DATASET_INFO}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="full", nargs="?")
    args = parser.parse_args()

    if args.mode == "smoke":
        # smoke 模式使用少量种子快速生成演示数据（约 30 条）
        train_seeds = load_seeds(TRAIN_DIR)[:5] or [{
            "seed_id": "smoke_demo",
            "scenario": "鹏友想预约小鹏车辆保养",
            "user_goal": "确认保养时段并完成预约",
            "tool_required": True,
            "tool_name": "service_booking",
        }]
        train_records = expand_to_target(train_seeds, 30, "smoke训练")
        validation_records = []
    else:
        train_seeds = load_seeds(TRAIN_DIR)
        validation_seeds = load_seeds(VALIDATION_DIR)
        train_records = expand_to_target(train_seeds, TRAIN_TARGET, "训练集")
        validation_records = expand_to_target(validation_seeds, VALIDATION_TARGET, "验证集")

    write_jsonl(TRAIN_OUTPUT, train_records)
    write_jsonl(VALIDATION_OUTPUT, validation_records)

    print("\n=== 构建统计 ===")
    print(f"模式: {args.mode}")
    print("人设: 小鹏汽车官方智能客服小P")
    print(f"训练输出样本: {len(train_records)}")
    print(f"验证输出样本: {len(validation_records)}")
    print(f"训练输出: {TRAIN_OUTPUT}")
    print(f"验证输出: {VALIDATION_OUTPUT}")
    print(register_dataset())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
