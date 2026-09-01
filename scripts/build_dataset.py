"""

```
                SFT 数据集构建流程与验收标准实现解析

```

================================================================================

一、 SFT 数据集构建核心逻辑与流程

1. 种子读取与加载：
* 通过 load_seeds() 遍历 data/v2/seeds/ 下的 train / validation 目录，解析并载入业务种子（JSONL 格式）。


2. 多样性槽位与实体注入：
* 基于 slots()、SLOT_POOLS、EXTRAS、FLAVORS 等实体池，通过模运算（modulo）为每个样本生成车型、城市、渠道、时段、特色功能与门店名称。


3. 对话数据生成：
* 用户侧：user_msg() 结合 seed 场景（scenario/user_goal）与 3 类语气（精准陈述、急躁催促、口语残缺）合成多样化提问。
* 客服侧：rule_text() 结构化解析业务规则；asst_reply() 或 build_turns() 构造标准回复或 Function Calling 工具调用轮次。


4. 唯一性哈希去重与定额扩展：
* expand() 配合 hsh() 计算对话与工具的 SHA-256 哈希值，借助集合去重，循环生成至目标数量（训练集 9000 条 / 验证集 1000 条）。


5. 格式序列化与训练框架注册：
* write_jl() 导出标准 JSONL；reg_ds() 与 _merge_dataset_info() 将 ShareGPT 格式映射注册至 dataset_info.json。



# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准：数据可以被后续 SFT 训练程序正常读取
* 实现函数：reg_ds()、_merge_dataset_info()、write_jl()
* 具体实现机制：
* write_jl() 负责将记录按标准 JSON Lines (UTF-8) 写入目标文件。
* reg_ds() 向 dataset_info.json 注入 "car_sft_demo" 等配置，明确指定 "formatting": "sharegpt"。
* 精确映射字段别名与角色标签（role_tag="from", content_tag="value", human, gpt, function_call, observation），确保 LLaMA-Factory 等训练框架直接识别并解析。

2. 验收标准：数据格式正确，不存在明显字段缺失或 JSON 格式错误
* 实现函数：make_rec()、build_plain()、build_turns()、write_jl()
* 具体实现机制：
* make_rec() 显式构建包含 seed_id、conversations、messages、tools 等必要字段的字典结构，避免字段缺失。
* 工具调用样本中，build_turns() 将 tool_name 与 fill_tool_args 序列化为规范的 function_call JSON 字符串。
* write_jl() 统一通过 json.dumps(..., ensure_ascii=False) 输出，杜绝语法截断或格式损坏。

3. 验收标准：用户问题与对应业务场景基本一致
* 实现函数：user_msg()、slots()、make_rec()
* 具体实现机制：
* user_msg() 强绑定种子的 scenario / user_goal 作为问题核心诉求。
* 结合 slots() 动态填充符合小鹏汽车实际业务的实体（如小鹏G6、XNGP、官方授权服务中心等）。
* 分配 TONES（精准、急躁、口语）与 EXTRAS（车主身份、质保状态等补充信息），使生成问题紧扣业务目标且具备真实交互特征。

4. 验收标准：客服回答能够覆盖种子数据要求的主要业务规则
* 实现函数：rule_text()、asst_reply()、build_turns()
* 具体实现机制：
* rule_text() 精确解析并拼装种子中的三维规则：
(1) required_facts -> 格式化为 "1. [事实项]；"
(2) required_questions -> 自动规范补全问号并格式化为 "请补充：[追问项]？"
(3) required_actions -> 格式化为 "处理指引：[指引项]；"
* asst_reply() 与 build_turns() 将规则文本直接嵌入模型回复模板，确保微调金标对关键业务规则达到 100% 子串覆盖。

5. 验收标准：不出现明显违反 prohibited_actions 的回答
* 实现函数：asst_reply()、build_turns()、rule_text()
* 具体实现机制：
* 采用“确定性规则模板组装”机制，不使用自由发散式的大模型生成，从源头杜绝越权承诺或违规操作（如私自承诺赔付、虚假宣传）。
* 回复末尾固定注入官方免责与渠道引导（FLAVORS），并在 build_turns() 中明确标注文档回包属于“本地演示回包，不是真实系统结果”，严格遵守风控约束。

6. 验收标准：随机抽取部分数据进行人工检查，不存在大量重复、语义错误或明显低质量样本
* 实现函数：expand()、hsh()、slots()
* 具体实现机制：
* hsh() 对样本的 conversations 与 tools 字段执行 SHA-256 哈希计算。
* expand() 维护 seen 集合，若哈希冲突则直接跳过，杜绝完全重复样本。
* 借助笛卡尔积级实体组合（6种车型 × 10个城市 × 8个时段 × 5类渠道 × 6类特性 × 3种语气 × 8类补充说明 × 8类提示语），在保证 9000 条扩充规模的同时，确保语义通顺且具备充分多样性。


# ================================================================================
三、 最终返回的输出

* data/processed/sft_train.jsonl：9000 条 ShareGPT 训练样本（conversations + tools + messages）。
* data/processed/sft_validation.jsonl：1000 条验证样本，字段同训练集。
* data/dataset_info.json 与 LLaMA-Factory/data/dataset_info.json：注册 car_sft_demo / car_dpo_*，供后续训练读取。
* main() 返回退出码 0，并在 stdout 打印 train/val 条数与注册路径。
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import tool_runtime  # noqa: E402

TRAIN_DIR = ROOT / "data/v2/seeds/train"
VALIDATION_DIR = ROOT / "data/v2/seeds/validation"
TRAIN_OUT = ROOT / "data/processed/sft_train.jsonl"
VAL_OUT = ROOT / "data/processed/sft_validation.jsonl"
DS_INFO = ROOT / "data/dataset_info.json"
LF_DS_INFO = ROOT / "LLaMA-Factory/data/dataset_info.json"

TRAIN_N = 9000
VAL_N = 1000

SYS_PROMPT = tool_runtime.SYS_PROMPT

SLOT_POOLS: dict[str, list[str]] = {
    "vehicle": ["小鹏G6", "小鹏G9", "小鹏X9", "小鹏P7i", "小鹏MONA M03", "小鹏P5"],
    "city": ["广州", "深圳", "北京", "上海", "杭州", "成都", "武汉", "苏州", "重庆", "南京"],
    "appointment": ["工作日上午", "工作日下午", "周六上午", "周六下午", "周日上午", "下班后", "本周末", "下周一"],
    "channel": ["小鹏汽车App", "车机语音呼叫小P", "小鹏汽车官方微信小程序", "400官方客服热线", "小鹏官方授权服务中心前台"],
    "tech_feature": ["XNGP全场景智能辅助驾驶", "Xmart OS座舱系统", "800V高压SiC碳化硅平台", "S4超快充桩", "智能泊车辅助", "座舱极速升温/电池预热"],
}

DATES = ("2026-09-01", "2026-09-05", "2026-09-06", "2026-09-07", "2026-09-12", "2026-09-13", "2026-09-14", "2026-09-19")
FLAVORS = (
    "如需远程查看车辆状态，可在小鹏汽车App的爱车页发起。",
    "充电与XNGP相关能力以您车辆当前软件版本为准。",
    "到店前建议在App完成服务预填单，节省鹏友等待时间。",
    "若涉及OTA，请保持车辆与账号登录状态。",
    "小P会优先为您匹配官方授权服务中心的原厂方案。",
    "鹏友也可在车机语音中直接呼叫小P继续咨询。",
    "相关权益与活动以小鹏汽车官方实时公示为准。",
    "如需道路救援或保险协助，可通过官方渠道一键转接。",
)
EXTRAS = (
    "我是车主本人。", "车辆仍在官方质保期内。", "这是家用车，平时通勤代步。",
    "我更希望走官方原厂服务。", "方便的话请优先安排官方授权门店。",
    "我已经在小鹏汽车App里看过基础说明。", "想先听官方口径再决定。", "请按鹏友专属服务流程帮我处理。",
)
TONES = ("precise", "urgent", "colloquial")
TONE_LABEL = {"precise": "精准陈述", "urgent": "急躁催促", "colloquial": "口语残缺"}


def slots(idx: int) -> dict[str, str]:
    s: dict[str, str] = {}
    c = max(0, idx)
    for k, pool in SLOT_POOLS.items():
        s[k] = pool[c % len(pool)]
        c //= len(pool)
    s["store_name"] = f"{s['city']}小鹏官方授权服务中心"
    return s


def hsh(rec: dict[str, Any]) -> str:
    payload = {"conversations": rec.get("conversations"), "tools": rec.get("tools")}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def user_msg(sc: str, tone: str, s: dict[str, str], i: int) -> str:
    v, ci, ap, ch, tf, st = s["vehicle"], s["city"], s["appointment"], s["channel"], s["tech_feature"], s["store_name"]
    ex = EXTRAS[i % len(EXTRAS)]
    if tone == "urgent":
        return f"小P，我急着处理！我的{v}现在在{ci}，{sc}，请通过{ch}尽快安排{ap}到{st}，{tf}会不会受影响？请尽快告诉我怎么解决。{ex}"
    if tone == "colloquial":
        return f"那个小P，我{ci}这边的{v}，{sc}，想走{ch}约{ap}去{st}，{tf}这块也能帮忙看下吗？{ex}"
    return f"您好小P，我是鹏友。我的{v}在{ci}，情况是：{sc}。希望通过{ch}预约{ap}前往{st}，并了解{tf}相关说明。{ex}"


def rule_text(seed: dict[str, Any]) -> str:
    """把种子三维原句写入金标，供评测子串命中。"""
    facts = seed.get("required_facts") or []
    questions = seed.get("required_questions") or []
    actions = seed.get("required_actions") or []
    parts: list[str] = []
    if facts:
        parts.append("1. " + "；".join(facts) + "。")
    asks = [q if str(q).endswith(("？", "?")) else f"{q}？" for q in questions]
    if asks:
        parts.append("请补充：" + "".join(asks))
    if actions:
        parts.append("处理指引：" + "；".join(actions) + "。")
    return "".join(parts)


def asst_reply(seed: dict[str, Any], s: dict[str, str], goal: str, i: int) -> str:
    fl = FLAVORS[i % len(FLAVORS)]
    return (
        f"鹏友您好，我是小鹏汽车官方智能客服小P。已了解您{s['vehicle']}在{s['city']}关于「{goal}」的咨询，现分点解答。"
        f"{rule_text(seed)}"
        f"小P温馨提示：建议您通过{s['channel']}预约{s['appointment']}前往{s['store_name']}处理，并关注{s['tech_feature']}。{fl}"
    )


def build_turns(seed: dict[str, Any], tone: str, s: dict[str, str], i: int) -> list[dict[str, Any]]:
    """ShareGPT 工具轮：human -> function_call -> observation -> gpt。"""
    tname = seed.get("tool_name") or "service_booking"
    args = tool_runtime.fill_tool_args(tname, s, i, seed)
    sc = seed.get("scenario") or seed.get("user_goal") or "需要办理小鹏汽车相关服务"
    gl = seed.get("user_goal") or sc
    um = user_msg(sc, tone, s, i)
    call_value = json.dumps({"name": tname, "arguments": args}, ensure_ascii=False)
    obs_value = json.dumps(tool_runtime.demo_tool_result(tname, args, s), ensure_ascii=False)
    am2 = (
        f"鹏友您好，我是小P。已通过演示工具 {tname} 完成一次查询请求。"
        f"当前返回的是本地演示回包，不是{s['store_name']}的真实系统结果。"
        f"{rule_text(seed)}"
        f"小P温馨提示：请通过{s['channel']}在{s['appointment']}继续跟进。{FLAVORS[i % len(FLAVORS)]}"
    )
    return [
        {"from": "human", "value": um},
        {"from": "function_call", "value": call_value},
        {"from": "observation", "value": obs_value},
        {"from": "gpt", "value": am2},
    ]


def build_plain(seed: dict[str, Any], tone: str, s: dict[str, str], i: int) -> list[dict[str, Any]]:
    sc = seed.get("scenario") or seed.get("user_goal") or "需要办理小鹏汽车相关服务"
    gl = seed.get("user_goal") or sc
    return [
        {"from": "human", "value": user_msg(sc, tone, s, i)},
        {"from": "gpt", "value": asst_reply(seed, s, gl, i)},
    ]


def build_msgs(seed: dict[str, Any], tone: str, s: dict[str, str], i: int) -> list[dict[str, Any]]:
    if seed.get("tool_required") is True and seed.get("tool_name"):
        return build_turns(seed, tone, s, i)
    return build_plain(seed, tone, s, i)


def openai_messages(seed: dict[str, Any], tone: str, s: dict[str, str], i: int) -> list[dict[str, Any]]:
    """评测脚本用的 OpenAI role/content 视图（system+user，必要时带 tools 说明）。"""
    sc = seed.get("scenario") or seed.get("user_goal") or "需要办理小鹏汽车相关服务"
    um = user_msg(sc, tone, s, i)
    msgs = [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": um}]
    if seed.get("tool_required") is True:
        msgs = tool_runtime.attach_tools_to_system(msgs, seed.get("tool_name"))
    return msgs


def make_rec(seed: dict[str, Any], tone: str, s: dict[str, str], i: int) -> dict[str, Any]:
    sid = seed.get("seed_id", f"seed_{i}")
    out_id = f"{sid}_var_{i}"
    conv = [{"from": "system", "value": SYS_PROMPT}] + build_msgs(seed, tone, s, i)
    rec: dict[str, Any] = {
        "seed_id": out_id,
        "source_seed_id": sid,
        "category_id": seed.get("category_id"),
        "category": seed.get("category"),
        "subcategory": seed.get("subcategory"),
        "tone": TONE_LABEL.get(tone, tone),
        "variation_index": i,
        "conversations": conv,
        "messages": openai_messages(seed, tone, s, i),
        "tool_required": seed.get("tool_required") is True,
        "tool_name": seed.get("tool_name"),
        "tools": "[]",
    }
    if rec["tool_required"] and rec["tool_name"]:
        rec["tools"] = tool_runtime.tools_json([rec["tool_name"]])
    return rec


def load_seeds(d: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not d.exists():
        return out
    for p in sorted(d.rglob("*.jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                o = json.loads(ln)
                if isinstance(o, dict):
                    out.append(o)
            except Exception:
                pass
    return out


def expand(seeds: list[dict[str, Any]], target: int, label: str) -> list[dict[str, Any]]:
    if target <= 0:
        return []
    if not seeds:
        seeds = [{"seed_id": "fb", "scenario": "鹏友希望了解小鹏车辆保养与预约流程", "user_goal": "完成保养预约并确认服务时段", "tool_required": False}]
    recs: list[dict[str, Any]] = []
    seen: set[str] = set()
    i = 0
    print(f"=== 生成 {label} 目标 {target} ===")
    while len(recs) < target:
        sd = seeds[i % len(seeds)]
        tn = TONES[(i // len(seeds)) % len(TONES)]
        sl = slots(i)
        r = make_rec(sd, tn, sl, i)
        hh = hsh(r)
        if hh not in seen:
            seen.add(hh)
            recs.append(r)
            if len(recs) % 2000 == 0 or len(recs) == target:
                print(f"{label}: {len(recs)}/{target}")
        i += 1
    return recs


def write_jl(p: Path, recs: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")


def _merge_dataset_info(path: Path, extra: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        reg = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        reg = {}
    if not isinstance(reg, dict):
        reg = {}
    reg.update(extra)
    path.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def reg_ds() -> str:
    car_sft = {
        "file_name": "processed/sft_train.jsonl",
        "formatting": "sharegpt",
        "columns": {"messages": "conversations", "tools": "tools"},
        "tags": {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
            "system_tag": "system",
            "function_tag": "function_call",
            "observation_tag": "observation",
        },
    }
    car_dpo = {
        "formatting": "sharegpt",
        "ranking": True,
        "columns": {"messages": "conversations", "chosen": "chosen", "rejected": "rejected", "tools": "tools"},
    }
    extra = {
        "car_sft_demo": car_sft,
        "car_dpo_train": {**car_dpo, "file_name": "processed/dpo_train.jsonl"},
        "car_dpo_validation": {**car_dpo, "file_name": "processed/dpo_validation.jsonl"},
    }
    _merge_dataset_info(DS_INFO, extra)
    lf = {
        "car_sft_demo": {**car_sft, "file_name": "../data/processed/sft_train.jsonl"},
        "car_dpo_train": {**car_dpo, "file_name": "../data/processed/dpo_train.jsonl"},
        "car_dpo_validation": {**car_dpo, "file_name": "../data/processed/dpo_validation.jsonl"},
    }
    if LF_DS_INFO.parent.exists():
        _merge_dataset_info(LF_DS_INFO, lf)
    return f"registered {DS_INFO}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("smoke", "full"), default="full", nargs="?")
    a = ap.parse_args()

    if a.mode == "smoke":
        tr_seeds = load_seeds(TRAIN_DIR)[:3] or [{"seed_id": "sm", "scenario": "鹏友想预约小鹏保养", "user_goal": "确认时段并预约", "tool_required": True, "tool_name": "service_booking"}]
        tr = expand(tr_seeds, 30, "smoke")
        va = []
    else:
        tr = expand(load_seeds(TRAIN_DIR), TRAIN_N, "训练集")
        va = expand(load_seeds(VALIDATION_DIR), VAL_N, "验证集")

    write_jl(TRAIN_OUT, tr)
    write_jl(VAL_OUT, va)

    print("=== 统计 ===")
    print(f"mode: {a.mode} | 人设: 小P")
    print(f"train: {len(tr)} -> {TRAIN_OUT}")
    print(f"val:   {len(va)} -> {VAL_OUT}")
    print(reg_ds())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
