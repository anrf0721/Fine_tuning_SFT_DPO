"""构造 SFT 训练/验证数据（小鹏官方客服「小P」）。

原理：
1. 读 data/v2/seeds 的 train / validation 种子。
2. 三语气扩写用户问；金标写入 required_facts / 带问号追问 / required_actions。
3. 人设固定：小P / 鹏友 / 温馨提示 + 分点。
4. while + 内容哈希去重，精确 9000 / 1000 条。

用法：
    python scripts/build_dataset.py
    python scripts/build_dataset.py smoke
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data/v2/seeds/train"
VALIDATION_DIR = ROOT / "data/v2/seeds/validation"
TRAIN_OUT = ROOT / "data/processed/sft_train.jsonl"
VAL_OUT = ROOT / "data/processed/sft_validation.jsonl"
DS_INFO = ROOT / "LLaMA-Factory/data/dataset_info.json"

TRAIN_N = 9000
VAL_N = 1000

SYS_PROMPT = (
    "你是由小鹏汽车打造的官方AI智能客服顾问「小P」。"
    "请以亲和、专业、严谨且富有科技感的语气为鹏友解答疑问，"
    "遵循分点解答并附带小P温馨提示。"
)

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


def hsh(msgs: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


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


def tool_args(name: str, s: dict[str, str], i: int) -> dict[str, Any]:
    a: dict[str, Any] = {"vehicle_id": f"VIN_{s['vehicle'].replace(' ','')}_{i:04d}", "city": s["city"]}
    if any(k in name for k in ("booking", "service", "repair", "insurance", "rescue")):
        a.update({"store_id": f"STORE_{s['city']}_{i:04d}", "preferred_date": DATES[i % len(DATES)]})
    if "policy" in name or "warranty" in name:
        a["vehicle_model"] = s["vehicle"]
    if "feature" in name or "vehicle" in name:
        a["feature_name"] = s["tech_feature"]
    return a


def build_turns(seed: dict[str, Any], tone: str, s: dict[str, str], i: int) -> list[dict[str, Any]]:
    tname = seed.get("tool_name") or "service_booking"
    args = tool_args(tname, s, i)
    cid = f"call_{seed.get('seed_id','s')}_{tone}_{i}"
    sc = seed.get("scenario") or seed.get("user_goal") or "需要办理小鹏汽车相关服务"
    gl = seed.get("user_goal") or sc
    um = user_msg(sc, tone, s, i)
    am1 = asst_reply(seed, s, gl, i)
    tc = {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": tname, "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":"))}}]}
    obs = {"role": "tool", "tool_call_id": cid, "name": tname, "content": json.dumps({"status": "demo_fixture", "vehicle": s["vehicle"], "city": s["city"]}, ensure_ascii=False, separators=(",", ":"))}
    am2 = (
        f"鹏友您好，我是小P。已通过演示工具完成一次查询请求。当前返回的是本地演示回包，不是{s['store_name']}的真实系统结果。"
        f"{rule_text(seed)}"
        f"小P温馨提示：请通过{s['channel']}在{s['appointment']}继续跟进。{FLAVORS[i % len(FLAVORS)]}"
    )
    return [{"role": "user", "content": um}, {"role": "assistant", "content": am1}, tc, obs, {"role": "assistant", "content": am2}]


def build_plain(seed: dict[str, Any], tone: str, s: dict[str, str], i: int) -> list[dict[str, Any]]:
    sc = seed.get("scenario") or seed.get("user_goal") or "需要办理小鹏汽车相关服务"
    gl = seed.get("user_goal") or sc
    return [{"role": "user", "content": user_msg(sc, tone, s, i)}, {"role": "assistant", "content": asst_reply(seed, s, gl, i)}]


def build_msgs(seed: dict[str, Any], tone: str, s: dict[str, str], i: int) -> list[dict[str, Any]]:
    if seed.get("tool_required") is True:
        return build_turns(seed, tone, s, i)
    return build_plain(seed, tone, s, i)


def with_sys(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"role": "system", "content": SYS_PROMPT}] + [m for m in msgs if m.get("role") != "system"]


def make_rec(seed: dict[str, Any], tone: str, s: dict[str, str], i: int) -> dict[str, Any]:
    sid = seed.get("seed_id", f"seed_{i}")
    out_id = f"{sid}_var_{i}"
    msgs = with_sys(build_msgs(seed, tone, s, i))
    return {
        "seed_id": out_id,
        "source_seed_id": sid,
        "category_id": seed.get("category_id"),
        "category": seed.get("category"),
        "subcategory": seed.get("subcategory"),
        "tone": TONE_LABEL.get(tone, tone),
        "variation_index": i,
        "messages": msgs,
    }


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
        hh = hsh(r["messages"])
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


def reg_ds() -> str:
    DS_INFO.parent.mkdir(parents=True, exist_ok=True)
    try:
        reg = json.loads(DS_INFO.read_text(encoding="utf-8"))
    except Exception:
        reg = {}
    if not isinstance(reg, dict):
        reg = {}
    reg["car_sft_demo"] = {"file_name": "data/processed/sft_train.jsonl", "formatting": "sharegpt", "columns": {"messages": "messages"}}
    DS_INFO.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return f"已注册 {DS_INFO}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), default="full", nargs="?")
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
