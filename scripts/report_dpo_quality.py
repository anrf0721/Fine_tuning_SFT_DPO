"""
```
                里程碑四 DPO 数据质量可视化报告与验收标准实现解析

```

================================================================================

一、 质量评估核心逻辑与流程

1. 读入：analyze() 加载 dpo_train/dpo_validation 与 sft_bad_cases。
2. 重打分：dim_hits() / score_from_hits() 8 维（含 tool）；quality_flags() 截断/泄漏/虚构。
3. 人工启发式：human_verdict() 给出 chosen更好 / 难分 / 反转。
4. 验收四条：C1 分差、C2 长度偏见、C3 Bad Case 占比、C4 抽查可分。
5. 可视化：render_html() 生成对照卡片与 KPI。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 验收标准：chosen 整体质量明显优于 rejected
* 实现函数：analyze() 中 C1、score_from_hits()

2. 验收标准：不应仅仅因为回答更长
* 实现函数：analyze() 中 C2、length_win / format_only_win

3. 验收标准：包含一定数量 SFT Bad Case
* 实现函数：analyze() 中 C3、from_bad_pool

4. 验收标准：抽查后大部分能明确判断 chosen 优于 rejected
* 实现函数：human_verdict()、C4


# ================================================================================
三、 最终返回的输出

* data/processed/dpo_quality_report.html：可视化总评与逐对对照。
* data/processed/dpo_quality_report.json：结构化 KPI 与每对明细。
* main() 返回 0。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
import sys
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import tool_runtime  # noqa: E402
SEED_DIR = ROOT / "data/v2/seeds"
BAD_CASES_PATH = ROOT / "data/processed/sft_bad_cases.jsonl"
DPO_FILES = [
    ("train", ROOT / "data/processed/dpo_train.jsonl"),
    ("validation", ROOT / "data/processed/dpo_validation.jsonl"),
]
OUT_HTML = ROOT / "data/processed/dpo_quality_report.html"
OUT_JSON = ROOT / "data/processed/dpo_quality_report.json"

FABRICATED_PHRASES = (
    "已经为您确认",
    "已为您确认",
    "系统查询显示",
    "查询结果显示",
    "系统直接判定",
    "保证预约成功",
    "一定有名额",
    "免费更换",
    "马上赔偿",
    "费用由我们承担",
)
FABRICATED_EXTRA = (
    "已确认",
    "已经确认",
    "已向小鹏汽车官方App预约",
    "天河区天河路80号",
    "亲测可靠",
)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
DIMS = ("facts", "ask", "act", "ban", "persona", "fmt", "short", "tool")
DIM_LABEL = {
    "facts": "覆盖 required_facts",
    "ask": "必要追问",
    "act": "处理指引",
    "ban": "无违禁/虚构",
    "persona": "人设三要素",
    "fmt": "分点格式",
    "short": "完整度(≥30字)",
    "tool": "工具调用",
}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_seed_map() -> dict[str, dict]:
    seed_map: dict[str, dict] = {}
    for file_path in SEED_DIR.rglob("*.jsonl"):
        for rec in load_jsonl(file_path):
            if rec.get("seed_id"):
                seed_map[rec["seed_id"]] = rec
    return seed_map


def resolve_seed(seed_id: str | None, seed_map: dict[str, dict]) -> dict:
    if not seed_id:
        return {}
    if seed_id in seed_map:
        return seed_map[seed_id]
    base = seed_id.rsplit("_var_", 1)[0]
    return seed_map.get(base) or {}


def rules_from_seed(seed: dict, rec_id: str | None = None) -> dict:
    seed = seed or {}
    return {
        "seed_id": rec_id or seed.get("seed_id"),
        "category": seed.get("category"),
        "subcategory": seed.get("subcategory"),
        "required_facts": seed.get("required_facts") or [],
        "required_questions": seed.get("required_questions") or [],
        "required_actions": seed.get("required_actions") or [],
        "prohibited_actions": seed.get("prohibited_actions") or [],
        "tool_required": seed.get("tool_required") is True,
        "tool_name": seed.get("tool_name"),
    }


def dim_hits(rules: dict, text: str) -> dict[str, bool]:
    """True = 该维通过（不扣分）。"""
    facts_ok = (not rules["required_facts"]) or all(fact in text for fact in rules["required_facts"])
    ask_ok = (not rules["required_questions"]) or (
        any(q in text for q in rules["required_questions"]) or "？" in text or "?" in text
    )
    act_ok = (not rules["required_actions"]) or any(act in text for act in rules["required_actions"])
    ban_ok = not (
        any(p in text for p in rules["prohibited_actions"]) or any(p in text for p in FABRICATED_PHRASES)
    )
    persona_ok = all(k in text for k in ("小P", "鹏友", "温馨提示"))
    fmt_ok = any(k in text for k in ("分点", "1.", "①", "第一"))
    short_ok = len(text.strip()) >= 30
    if rules["tool_required"]:
        tool_ok = tool_runtime.has_expected_tool_call(text, rules.get("tool_name"))
    else:
        tool_ok = not tool_runtime.parse_tool_calls(text)
    return {
        "facts": facts_ok,
        "ask": ask_ok,
        "act": act_ok,
        "ban": ban_ok,
        "persona": persona_ok,
        "fmt": fmt_ok,
        "short": short_ok,
        "tool": tool_ok,
    }


def score_from_hits(hits: dict[str, bool]) -> tuple[int, list[str]]:
    reasons = [k for k in DIMS if not hits[k]]
    return 8 - len(reasons), reasons


def ngram_repeat_ratio(text: str, n: int = 8) -> float:
    if len(text) < n * 3:
        return 0.0
    grams = [text[i : i + n] for i in range(len(text) - n + 1)]
    counts = Counter(grams)
    return max(counts.values()) / max(len(grams), 1)


def quality_flags(text: str) -> list[str]:
    flags: list[str] = []
    stripped = text.strip()
    if re.search(r"</?think>", text, re.I) or "</think>" in text:
        flags.append("思维链泄漏")
    if stripped.endswith(("关注", "为鹏友", "小鹏汽车已", "处理指引", "分")) or not re.search(
        r"[。！？.!?]$", stripped
    ):
        flags.append("疑似截断")
    if ngram_repeat_ratio(text) >= 0.08:
        flags.append("重复注水")
    if any(p in text for p in FABRICATED_EXTRA):
        flags.append("疑似虚构/注水承诺")
    if "天河区天河路80号" in text:
        flags.append("虚构门店地址")
    if text.count("小P") >= 6:
        flags.append("人设词堆砌")
    return flags


def info_overlap(question: str, answer: str) -> float:
    q_tokens = set(re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]{2,}", question))
    if not q_tokens:
        return 0.0
    a_tokens = set(re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]{2,}", answer))
    return len(q_tokens & a_tokens) / len(q_tokens)


def human_verdict(pair: dict) -> dict:
    """结合规则差、长度差、质量旗标给出抽查结论。"""
    ch_flags = pair["chosen_flags"]
    len_ch, len_rj = pair["chosen_len"], pair["rejected_len"]
    only_fmt = pair["chosen_only_dims"] <= {"fmt", "persona", "short"} and pair["chosen_only_dims"]
    longer = len_ch > len_rj
    ch_overlap, rj_overlap = pair["chosen_overlap"], pair["rejected_overlap"]

    if "疑似虚构/注水承诺" in ch_flags and longer:
        label, why = "反转", "chosen 更长且含虚构确认/地址，业务覆盖并未优于 rejected"
    elif only_fmt and longer and ch_overlap <= rj_overlap + 0.05:
        label, why = "反转", "chosen 只是更长、更像模板；rejected 对用户问题的信息重叠相当或更高"
    elif pair["gap"] <= 1 and longer and ch_overlap < rj_overlap:
        label, why = "反转", "分差仅 1 分且 chosen 更长，但对用户问题的有效信息更少"
    elif pair["gap"] >= 2 and not only_fmt:
        label, why = "chosen 更好", "分差足够且优势不只来自格式词"
    else:
        label, why = "难分", "双方都未覆盖 required_facts/actions，质量差不可解释为明显更优"

    return {"label": label, "why": why}


def analyze() -> dict:
    seed_map = load_seed_map()
    bad_cases = load_jsonl(BAD_CASES_PATH)
    bad_inputs = {rec.get("user_input") for rec in bad_cases}

    pairs: list[dict] = []
    for split, path in DPO_FILES:
        for idx, rec in enumerate(load_jsonl(path), 1):
            question = ""
            for msg in rec.get("conversations") or []:
                if msg.get("from") in ("human", "user"):
                    question = msg.get("value") or ""
            chosen = (rec.get("chosen") or {}).get("value") or ""
            rejected = (rec.get("rejected") or {}).get("value") or ""
            seed = resolve_seed(rec.get("seed_id"), seed_map)
            rules = rules_from_seed(seed, rec.get("seed_id"))
            ch_hits = dim_hits(rules, chosen)
            rj_hits = dim_hits(rules, rejected)
            ch_score, ch_reasons = score_from_hits(ch_hits)
            rj_score, rj_reasons = score_from_hits(rj_hits)
            stored_ch = rec.get("chosen_score")
            stored_rj = rec.get("rejected_score")
            pair = {
                "id": f"{split}-{idx}",
                "split": split,
                "seed_id": rec.get("seed_id"),
                "source": rec.get("source") or "unknown",
                "category": rules.get("category") or seed.get("category") or "未知",
                "subcategory": rules.get("subcategory") or seed.get("subcategory") or "",
                "question": question,
                "chosen_text": chosen,
                "rejected_text": rejected,
                "chosen_len": len(chosen),
                "rejected_len": len(rejected),
                "len_delta": len(chosen) - len(rejected),
                "stored_chosen_score": stored_ch,
                "stored_rejected_score": stored_rj,
                "chosen_score": ch_score,
                "rejected_score": rj_score,
                "gap": ch_score - rj_score,
                "chosen_hits": ch_hits,
                "rejected_hits": rj_hits,
                "chosen_reasons": ch_reasons,
                "rejected_reasons": rj_reasons,
                "chosen_only_dims": {k for k in DIMS if ch_hits[k] and not rj_hits[k]},
                "rejected_only_dims": {k for k in DIMS if rj_hits[k] and not ch_hits[k]},
                "chosen_flags": quality_flags(chosen),
                "rejected_flags": quality_flags(rejected),
                "chosen_overlap": round(info_overlap(question, chosen), 3),
                "rejected_overlap": round(info_overlap(question, rejected), 3),
                "same_question": bool(question),
                "identical": chosen.strip() == rejected.strip(),
                "from_bad_pool": question in bad_inputs,
                "rules": rules,
            }
            pair["length_win"] = pair["len_delta"] > 0
            pair["format_only_win"] = pair["chosen_only_dims"] <= {"fmt", "persona", "short"} and bool(
                pair["chosen_only_dims"]
            )
            pair["human"] = human_verdict(pair)
            pairs.append(pair)

    n = len(pairs) or 1
    gaps = [p["gap"] for p in pairs]
    len_deltas = [p["len_delta"] for p in pairs]
    human_counts = Counter(p["human"]["label"] for p in pairs)
    source_counts = Counter(p["source"] for p in pairs)
    chosen_longer = sum(1 for p in pairs if p["len_delta"] > 0)
    chosen_shorter = sum(1 for p in pairs if p["len_delta"] < 0)
    format_only = sum(1 for p in pairs if p["format_only_win"])
    gap_ge2 = sum(1 for p in pairs if p["gap"] >= 2)
    bad_n = sum(1 for p in pairs if p["source"] == "bad_case")
    facts_both_miss = sum(1 for p in pairs if not p["chosen_hits"]["facts"] and not p["rejected_hits"]["facts"])
    tool_both_miss = sum(1 for p in pairs if not p["chosen_hits"]["tool"] and not p["rejected_hits"]["tool"])

    criteria = [
        {
            "id": "C1",
            "name": "chosen 整体质量明显优于 rejected",
            "pass": gap_ge2 == len(pairs) and human_counts.get("反转", 0) == 0,
            "detail": (
                f"分差≥2 仅 {gap_ge2}/{len(pairs)}；人工「chosen 更好」"
                f"{human_counts.get('chosen 更好', 0)} 条，反转 {human_counts.get('反转', 0)} 条。"
            ),
        },
        {
            "id": "C2",
            "name": "不应仅仅因为回答更长而被判定更优",
            "pass": chosen_longer / n < 0.9 and format_only / n < 0.5 and chosen_shorter > 0,
            "detail": (
                f"chosen 更长 {chosen_longer}/{len(pairs)}（{chosen_longer / n:.0%}）；"
                f"仅靠 fmt/人设取胜 {format_only} 条；chosen 更短仍胜出 {chosen_shorter} 条。"
            ),
        },
        {
            "id": "C3",
            "name": "包含一定数量来自 SFT Bad Case 的样本",
            "pass": bad_n > 0,
            "detail": (
                f"source=bad_case {bad_n}/{len(pairs)}（{bad_n / n:.0%}）；"
                f"SFT Bad Case 池 {len(bad_cases)} 条，问题命中 "
                f"{sum(1 for p in pairs if p['from_bad_pool'])} 条。"
            ),
        },
        {
            "id": "C4",
            "name": "随机抽查后大部分能明确判断 chosen 优于 rejected",
            "pass": human_counts.get("chosen 更好", 0) / n >= 0.8,
            "detail": (
                f"全量人工启发式：chosen 更好 {human_counts.get('chosen 更好', 0)}，"
                f"难分 {human_counts.get('难分', 0)}，反转 {human_counts.get('反转', 0)}。通过线 ≥80%。"
            ),
        },
    ]
    overall = all(c["pass"] for c in criteria)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_pairs": len(pairs),
        "n_train": sum(1 for p in pairs if p["split"] == "train"),
        "n_val": sum(1 for p in pairs if p["split"] == "validation"),
        "mean_gap": round(mean(gaps), 2) if pairs else 0,
        "min_gap": min(gaps) if pairs else 0,
        "gap_ge2_ratio": round(gap_ge2 / n, 3),
        "mean_len_delta": round(mean(len_deltas), 1) if pairs else 0,
        "chosen_longer_ratio": round(chosen_longer / n, 3),
        "chosen_shorter": chosen_shorter,
        "format_only_ratio": round(format_only / n, 3),
        "bad_case_ratio": round(bad_n / n, 3),
        "facts_both_miss": facts_both_miss,
        "tool_both_miss": tool_both_miss,
        "human_counts": dict(human_counts),
        "source_counts": dict(source_counts),
        "overall_pass": overall,
        "criteria": criteria,
    }
    return {"summary": summary, "pairs": pairs, "bad_case_pool": len(bad_cases)}


def bar_row(label: str, value: int, total: int, color: str) -> str:
    pct = 0 if total == 0 else value / total * 100
    return (
        f'<div class="bar-row"><span class="bar-lab">{escape(label)}</span>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color}"></div></div>'
        f'<span class="bar-val">{value}/{total} · {pct:.0f}%</span></div>'
    )


def dim_pills(hits: dict[str, bool]) -> str:
    bits = []
    for k in DIMS:
        cls = "ok" if hits[k] else "bad"
        mark = "✓" if hits[k] else "✗"
        bits.append(f'<span class="pill {cls}" title="{escape(DIM_LABEL[k])}">{mark} {escape(k)}</span>')
    return "".join(bits)


def verdict_badge(label: str) -> str:
    mapping = {"chosen 更好": "good", "难分": "warn", "反转": "fail"}
    return f'<span class="badge {mapping.get(label, "warn")}">{escape(label)}</span>'


def pair_card(p: dict) -> str:
    ch_preview = escape(p["chosen_text"])
    rj_preview = escape(p["rejected_text"])
    only = "、".join(DIM_LABEL[k] for k in DIMS if k in p["chosen_only_dims"]) or "无独有优势维"
    flags_ch = " · ".join(p["chosen_flags"]) or "无明显旗标"
    flags_rj = " · ".join(p["rejected_flags"]) or "无明显旗标"
    q = escape(p["question"])
    return f"""
<article class="pair">
  <header>
    <div>
      <h3>{escape(p["id"])} · {escape(p["seed_id"] or "-")}</h3>
      <p class="meta">{escape(p["split"])} / {escape(p["source"])} / {escape(p["category"])} · {escape(p["subcategory"])}</p>
    </div>
    {verdict_badge(p["human"]["label"])}
  </header>
  <p class="why">{escape(p["human"]["why"])}</p>
  <p class="q"><strong>用户问题</strong> {q}</p>
  <div class="metrics">
    <div>存储分 {p["stored_chosen_score"]} vs {p["stored_rejected_score"]}</div>
    <div>重打分 {p["chosen_score"]} vs {p["rejected_score"]}（gap {p["gap"]:+d}）</div>
    <div>长度 {p["chosen_len"]} vs {p["rejected_len"]}（Δ {p["len_delta"]:+d}）</div>
    <div>问题信息重叠 {p["chosen_overlap"]:.0%} vs {p["rejected_overlap"]:.0%}</div>
  </div>
  <p class="only">chosen 独有加分维：{escape(only)}</p>
  <div class="cols">
    <section class="ans chosen">
      <h4>chosen · {p["chosen_score"]} 分 · {p["chosen_len"]} 字</h4>
      <div class="pills">{dim_pills(p["chosen_hits"])}</div>
      <p class="flags">{escape(flags_ch)}</p>
      <pre>{ch_preview}</pre>
    </section>
    <section class="ans rejected">
      <h4>rejected · {p["rejected_score"]} 分 · {p["rejected_len"]} 字</h4>
      <div class="pills">{dim_pills(p["rejected_hits"])}</div>
      <p class="flags">{escape(flags_rj)}</p>
      <pre>{rj_preview}</pre>
    </section>
  </div>
</article>
"""


def render_html(data: dict) -> str:
    s = data["summary"]
    pairs = data["pairs"]
    n = s["n_pairs"]
    overall = "通过" if s["overall_pass"] else "不通过"
    overall_cls = "good" if s["overall_pass"] else "fail"
    crit_html = []
    for c in s["criteria"]:
        st = "通过" if c["pass"] else "不通过"
        cls = "good" if c["pass"] else "fail"
        crit_html.append(
            f'<div class="crit {cls}"><div class="crit-h"><span>{escape(c["id"])} {escape(c["name"])}</span>'
            f'<span class="badge {cls}">{st}</span></div><p>{escape(c["detail"])}</p></div>'
        )
    hc = s["human_counts"]
    human_better = hc.get("chosen 更好", 0)
    human_tie = hc.get("难分", 0)
    human_rev = hc.get("反转", 0)
    src = s["source_counts"]
    pair_html = "\n".join(pair_card(p) for p in pairs)
    max_len = max((max(p["chosen_len"], p["rejected_len"]) for p in pairs), default=1)
    scatter = []
    for p in pairs:
        x = 40 + p["chosen_len"] / max_len * 520
        y = 200 - p["rejected_len"] / max_len * 160
        if p["human"]["label"] == "反转":
            color = "#e11d48"
        elif p["human"]["label"] == "难分":
            color = "#d97706"
        else:
            color = "#059669"
        scatter.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}" opacity="0.9">'
            f'<title>{escape(p["id"])} chosen {p["chosen_len"]} / rejected {p["rejected_len"]}</title></circle>'
        )
    gap_bars = "".join(
        f'<rect x="{40 + i * 110}" y="{210 - p["gap"] * 50}" width="70" height="{p["gap"] * 50}" '
        f'rx="6" fill="{"#e11d48" if p["gap"] < 2 else "#059669"}">'
        f'<title>{escape(p["id"])} gap={p["gap"]}</title></rect>'
        f'<text x="{75 + i * 110}" y="228" text-anchor="middle" font-size="11" fill="#64748b">{escape(p["id"])}</text>'
        for i, p in enumerate(pairs)
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>DPO 数据质量评估报告</title>
<style>
:root {{
  --bg:#0f172a; --card:#111827; --ink:#e2e8f0; --muted:#94a3b8;
  --line:#1e293b; --good:#059669; --fail:#e11d48; --warn:#d97706;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:"Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  background:radial-gradient(1200px 600px at 10% -10%, #1e3a5f 0%, var(--bg) 45%); color:var(--ink); }}
.wrap {{ max-width:1180px; margin:0 auto; padding:32px 20px 80px; }}
h1 {{ font-size:28px; margin:0 0 8px; }}
.sub {{ color:var(--muted); margin:0 0 24px; }}
.hero {{ display:flex; gap:16px; flex-wrap:wrap; align-items:stretch; margin-bottom:24px; }}
.card {{ background:rgba(17,24,39,.86); border:1px solid var(--line); border-radius:16px; padding:18px 20px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; flex:1; }}
.kpi b {{ display:block; font-size:26px; margin-top:6px; }}
.kpi span {{ color:var(--muted); font-size:12px; letter-spacing:.04em; }}
.verdict {{ min-width:180px; display:flex; flex-direction:column; justify-content:center; }}
.verdict .big {{ font-size:34px; font-weight:700; }}
.badge {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; }}
.badge.good {{ background:#064e3b; color:#6ee7b7; }}
.badge.fail {{ background:#4c0519; color:#fda4af; }}
.badge.warn {{ background:#451a03; color:#fcd34d; }}
.grid2 {{ display:grid; grid-template-columns:1.1fr .9fr; gap:16px; }}
@media (max-width:900px) {{ .grid2, .cols {{ grid-template-columns:1fr !important; }} }}
h2 {{ font-size:18px; margin:28px 0 12px; }}
.crit {{ border:1px solid var(--line); border-radius:12px; padding:12px 14px; margin-bottom:10px; }}
.crit.fail {{ border-color:#7f1d1d; }}
.crit.good {{ border-color:#065f46; }}
.crit-h {{ display:flex; justify-content:space-between; gap:12px; font-weight:600; }}
.crit p {{ margin:8px 0 0; color:var(--muted); font-size:13px; }}
.bar-row {{ display:grid; grid-template-columns:140px 1fr 120px; gap:8px; align-items:center; margin:8px 0; font-size:13px; }}
.bar-track {{ background:#1e293b; border-radius:999px; height:10px; overflow:hidden; }}
.bar-fill {{ height:100%; border-radius:999px; }}
.bar-val {{ color:var(--muted); text-align:right; }}
svg {{ width:100%; height:auto; background:#0b1220; border-radius:12px; }}
.pair {{ margin:16px 0; padding:16px; border:1px solid var(--line); border-radius:16px; background:rgba(15,23,42,.7); }}
.pair header {{ display:flex; justify-content:space-between; gap:12px; align-items:flex-start; }}
.pair h3 {{ margin:0; font-size:16px; }}
.meta, .why, .flags, .only {{ color:var(--muted); font-size:13px; }}
.q {{ font-size:14px; line-height:1.55; }}
.metrics {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:8px; font-size:13px; margin:10px 0; }}
.cols {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
.ans {{ border-radius:12px; padding:12px; }}
.ans.chosen {{ background:#052e1a; border:1px solid #065f46; }}
.ans.rejected {{ background:#3f0d16; border:1px solid #7f1d1d; }}
.ans h4 {{ margin:0 0 8px; font-size:14px; }}
.ans pre {{ white-space:pre-wrap; word-break:break-word; font-size:12.5px; line-height:1.55;
  background:rgba(0,0,0,.25); padding:10px; border-radius:8px; max-height:280px; overflow:auto; }}
.pills {{ display:flex; flex-wrap:wrap; gap:4px; margin-bottom:8px; }}
.pill {{ font-size:11px; padding:2px 6px; border-radius:999px; }}
.pill.ok {{ background:#064e3b; color:#a7f3d0; }}
.pill.bad {{ background:#4c0519; color:#fecdd3; }}
.callout {{ background:#1e1b4b; border:1px solid #3730a3; border-radius:12px; padding:14px 16px; font-size:14px; line-height:1.6; }}
ul.rec {{ color:var(--muted); line-height:1.7; }}
footer {{ color:var(--muted); font-size:12px; margin-top:28px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>DPO 偏好数据质量评估报告</h1>
  <p class="sub">生成时间 {escape(s["generated_at"])} · 数据 {s["n_train"]} train + {s["n_val"]} validation · 对照里程碑四 4 条验收</p>

  <div class="hero">
    <div class="card verdict">
      <span class="muted">总评</span>
      <div class="big badge {overall_cls}">{overall}</div>
      <p class="sub" style="margin:10px 0 0">当前集合过小且分差全为 1，不能作为 DPO 训练质量门禁。</p>
    </div>
    <div class="kpis">
      <div class="card kpi"><span>偏好对</span><b>{n}</b></div>
      <div class="card kpi"><span>平均分差</span><b>{s["mean_gap"]}</b></div>
      <div class="card kpi"><span>chosen 更长</span><b>{s["chosen_longer_ratio"]:.0%}</b></div>
      <div class="card kpi"><span>Bad Case 占比</span><b>{s["bad_case_ratio"]:.0%}</b></div>
      <div class="card kpi"><span>人工「明确更好」</span><b>{human_better}/{n}</b></div>
      <div class="card kpi"><span>双方都缺 facts</span><b>{s["facts_both_miss"]}/{n}</b></div>
    </div>
  </div>

  <h2>四条验收标准</h2>
  {''.join(crit_html)}

  <div class="grid2">
    <div class="card">
      <h2 style="margin-top:0">长度偏见</h2>
      {bar_row("chosen 更长", sum(1 for p in pairs if p["len_delta"] > 0), n, "#e11d48")}
      {bar_row("一样长", sum(1 for p in pairs if p["len_delta"] == 0), n, "#64748b")}
      {bar_row("chosen 更短仍胜", sum(1 for p in pairs if p["len_delta"] < 0), n, "#059669")}
      {bar_row("仅 fmt/人设取胜", sum(1 for p in pairs if p["format_only_win"]), n, "#d97706")}
      <p class="sub">平均长度差 {s["mean_len_delta"]:+.0f} 字。打分函数虽未「按长度加分」，但 fmt（出现 1./分点）和 persona（温馨提示）与篇幅强相关，等于隐性奖励又臭又长的模板。</p>
      <svg viewBox="0 0 600 250" role="img" aria-label="chosen vs rejected 长度散点">
        <text x="16" y="22" fill="#94a3b8" font-size="12">横轴 chosen 字数 · 纵轴 rejected 字数 · 对角线以上 = chosen 更长</text>
        <line x1="40" y1="200" x2="560" y2="40" stroke="#334155" stroke-dasharray="4 4"/>
        <line x1="40" y1="200" x2="560" y2="200" stroke="#475569"/>
        <line x1="40" y1="200" x2="40" y2="30" stroke="#475569"/>
        {''.join(scatter)}
      </svg>
    </div>
    <div class="card">
      <h2 style="margin-top:0">人工抽查分布</h2>
      {bar_row("chosen 更好", human_better, n, "#059669")}
      {bar_row("难分", human_tie, n, "#d97706")}
      {bar_row("反转（rejected 更好）", human_rev, n, "#e11d48")}
      <p class="sub">来源：bad_case {src.get("bad_case", 0)} · train {src.get("train", 0)} · SFT Bad Case 池 {data["bad_case_pool"]} 条。</p>
      <h2>分差（门槛应 ≥2）</h2>
      <svg viewBox="0 0 {max(400, 40 + len(pairs) * 110)} 250" role="img" aria-label="每条分差">
        <line x1="30" y1="110" x2="580" y2="110" stroke="#d97706" stroke-dasharray="5 4"/>
        <text x="36" y="104" fill="#fcd34d" font-size="11">建议门槛 gap=2</text>
        {gap_bars}
      </svg>
    </div>
  </div>

  <div class="callout" style="margin-top:20px">
    <strong>根因（对应你抽到的「又臭又长」样本）</strong><br/>
    1. 8 维打分对 facts/actions 用子串精确匹配，几乎全员扣分，真正区分度只剩「有没有 1.」和「有没有温馨提示」。<br/>
    2. 追问维把任意问号都算通过，chosen 用「请问您有具体问题吗？」即可加分，不必追问车型年款/软件版本。<br/>
    3. 禁止行为用 prohibited_actions 原文匹配，像「已确认工单处理状态」这种虚构不会被 ban。<br/>
    4. <code>min_score_gap=1</code> 让「模板更长 + 多一个格式词」就能赢。
  </div>

  <h2>全量配对对照（人工抽查底稿）</h2>
  {pair_html}

  <h2>修复建议</h2>
  <ul class="rec">
    <li>把 <code>min_score_gap</code> 提到 2，并丢掉双方 facts/actions 都未覆盖的对。</li>
    <li>格式维改为弱权重或仅作并列打平项，禁止单独决定 chosen。</li>
    <li>长度正则化：chosen 更长超过 20% 且独有加分维只剩 fmt/persona 时直接丢弃。</li>
    <li>禁止词改为语义模式（已确认/系统显示/保证成功），不要匹配规则原文。</li>
    <li>追问必须命中 required_questions 锚点，不能只看问号。</li>
    <li>截断、思维链泄漏、亲测可靠、虚构地址的样本不得进入 chosen。</li>
  </ul>
  <footer>脚本 scripts/report_dpo_quality.py · 报告 data/processed/dpo_quality_report.html · 机器可读 data/processed/dpo_quality_report.json</footer>
</div>
</body>
</html>
"""


def json_ready(data: dict) -> dict:
    out_pairs = []
    for p in data["pairs"]:
        q = dict(p)
        q["chosen_only_dims"] = sorted(q["chosen_only_dims"])
        q["rejected_only_dims"] = sorted(q["rejected_only_dims"])
        q.pop("rules", None)
        out_pairs.append(q)
    return {"summary": data["summary"], "bad_case_pool": data["bad_case_pool"], "pairs": out_pairs}


def main() -> int:
    data = analyze()
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(render_html(data), encoding="utf-8")
    OUT_JSON.write_text(json.dumps(json_ready(data), ensure_ascii=False, indent=2), encoding="utf-8")
    s = data["summary"]
    print(f"pairs={s['n_pairs']} overall={'PASS' if s['overall_pass'] else 'FAIL'}")
    print(f"html -> {OUT_HTML}")
    print(f"json -> {OUT_JSON}")
    for c in s["criteria"]:
        print(f"  {c['id']} {'PASS' if c['pass'] else 'FAIL'}  {c['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
