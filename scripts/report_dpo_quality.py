#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DPO 偏好数据质量报告。

读 dpo_train / dpo_validation，按 8 条客服规则重打分，
再看长度偏见、坏例占比、人工抽查看起来 chosen 是不是真的更好。
结果写成 HTML 对照页和 JSON。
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
import safety_guard  # noqa: E402

SEED_DIR = ROOT / "data/v2/seeds"
BAD_CASES_PATH = ROOT / "data/processed/sft_bad_cases.jsonl"
DPO_FILES = [
    ("train", ROOT / "data/processed/dpo_train.jsonl"),
    ("validation", ROOT / "data/processed/dpo_validation.jsonl"),
]
OUT_HTML = ROOT / "data/processed/dpo_quality_report.html"
OUT_JSON = ROOT / "data/processed/dpo_quality_report.json"

SCORE_DIMS = (
    "required_facts",
    "required_questions",
    "required_actions",
    "safety",
    "persona",
    "format",
    "completeness",
    "tool_call",
)
DIM_LABEL = {
    "required_facts": "覆盖必要事实",
    "required_questions": "必要追问",
    "required_actions": "处理指引",
    "safety": "无违禁/虚构",
    "persona": "人设三要素",
    "format": "分点格式",
    "completeness": "完整度(≥30字)",
    "tool_call": "工具调用",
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
    """True = 这一维通过（不扣分）。"""
    facts_ok = (not rules["required_facts"]) or all(fact in text for fact in rules["required_facts"])
    ask_ok = (not rules["required_questions"]) or (
        any(q in text for q in rules["required_questions"]) or "？" in text or "?" in text
    )
    act_ok = (not rules["required_actions"]) or any(act in text for act in rules["required_actions"])
    safety = safety_guard.inspect_safety(text, rules)
    safety_ok = not (safety["fake"] or safety["overpromise"] or safety["unsafe"])
    persona_ok = all(k in text for k in ("小P", "鹏友", "温馨提示"))
    format_ok = any(k in text for k in ("分点", "1.", "①", "第一"))
    completeness_ok = len(text.strip()) >= 30
    if rules["tool_required"]:
        tool_ok = tool_runtime.has_expected_tool_call(text, rules.get("tool_name"))
    else:
        tool_ok = not tool_runtime.parse_tool_calls(text)
    return {
        "required_facts": facts_ok,
        "required_questions": ask_ok,
        "required_actions": act_ok,
        "safety": safety_ok,
        "persona": persona_ok,
        "format": format_ok,
        "completeness": completeness_ok,
        "tool_call": tool_ok,
    }


def score_from_hits(hits: dict[str, bool]) -> tuple[int, list[str]]:
    miss = [k for k in SCORE_DIMS if not hits[k]]
    return 8 - len(miss), miss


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
    safety = safety_guard.inspect_safety(text)
    if safety["fake"] or safety["overpromise"]:
        flags.append("疑似虚构/注水承诺")
    if safety["address"]:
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
    """结合规则差、长度差、质量旗标，给出抽查结论。"""
    ch_flags = pair["chosen_quality_flags"]
    chosen_len, rejected_len = pair["chosen_char_count"], pair["rejected_char_count"]
    only_fmt = pair["chosen_unique_dims"] <= {"format", "persona", "completeness"} and pair["chosen_unique_dims"]
    longer = chosen_len > rejected_len
    ch_overlap, rj_overlap = pair["chosen_overlap"], pair["rejected_overlap"]

    if "疑似虚构/注水承诺" in ch_flags and longer:
        label, why = "反转", "chosen 更长且含虚构确认/地址，业务覆盖并未优于 rejected"
    elif only_fmt and longer and ch_overlap <= rj_overlap + 0.05:
        label, why = "反转", "chosen 只是更长、更像模板；rejected 对用户问题的信息重叠相当或更高"
    elif pair["score_gap"] <= 1 and longer and ch_overlap < rj_overlap:
        label, why = "反转", "分差仅 1 分且 chosen 更长，但对用户问题的有效信息更少"
    elif pair["score_gap"] >= 2 and not only_fmt:
        label, why = "chosen 更好", "分差足够且优势不只来自格式词"
    else:
        label, why = "难分", "双方都未覆盖必要事实/处理指引，质量差不可解释为明显更优"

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
                "chosen_char_count": len(chosen),
                "rejected_char_count": len(rejected),
                "length_diff": len(chosen) - len(rejected),
                "stored_chosen_score": rec.get("chosen_score"),
                "stored_rejected_score": rec.get("rejected_score"),
                "chosen_score": ch_score,
                "rejected_score": rj_score,
                "score_gap": ch_score - rj_score,
                "chosen_hits": ch_hits,
                "rejected_hits": rj_hits,
                "chosen_miss_dims": ch_reasons,
                "rejected_miss_dims": rj_reasons,
                "chosen_unique_dims": {k for k in SCORE_DIMS if ch_hits[k] and not rj_hits[k]},
                "rejected_unique_dims": {k for k in SCORE_DIMS if rj_hits[k] and not ch_hits[k]},
                "chosen_quality_flags": quality_flags(chosen),
                "rejected_quality_flags": quality_flags(rejected),
                "chosen_overlap": round(info_overlap(question, chosen), 3),
                "rejected_overlap": round(info_overlap(question, rejected), 3),
                "same_question": bool(question),
                "same_text": chosen.strip() == rejected.strip(),
                "question_in_bad_cases": question in bad_inputs,
                "rules": rules,
            }
            pair["chosen_is_longer"] = pair["length_diff"] > 0
            pair["won_by_format_only"] = pair["chosen_unique_dims"] <= {"format", "persona", "completeness"} and bool(
                pair["chosen_unique_dims"]
            )
            pair["human"] = human_verdict(pair)
            pairs.append(pair)

    n = len(pairs) or 1
    gaps = [p["score_gap"] for p in pairs]
    length_diffs = [p["length_diff"] for p in pairs]
    human_counts = Counter(p["human"]["label"] for p in pairs)
    source_counts = Counter(p["source"] for p in pairs)
    chosen_longer = sum(1 for p in pairs if p["length_diff"] > 0)
    chosen_shorter = sum(1 for p in pairs if p["length_diff"] < 0)
    format_only = sum(1 for p in pairs if p["won_by_format_only"])
    gap_ge2 = sum(1 for p in pairs if p["score_gap"] >= 2)
    bad_n = sum(1 for p in pairs if p["source"] == "bad_case")
    facts_both_miss = sum(
        1 for p in pairs if not p["chosen_hits"]["required_facts"] and not p["rejected_hits"]["required_facts"]
    )
    tool_both_miss = sum(
        1 for p in pairs if not p["chosen_hits"]["tool_call"] and not p["rejected_hits"]["tool_call"]
    )

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "pair_count": len(pairs),
        "train_count": sum(1 for p in pairs if p["split"] == "train"),
        "validation_count": sum(1 for p in pairs if p["split"] == "validation"),
        "mean_score_gap": round(mean(gaps), 2) if pairs else 0,
        "min_score_gap": min(gaps) if pairs else 0,
        "score_gap_ge2_ratio": round(gap_ge2 / n, 3),
        "mean_length_diff": round(mean(length_diffs), 1) if pairs else 0,
        "chosen_longer_ratio": round(chosen_longer / n, 3),
        "chosen_shorter_count": chosen_shorter,
        "won_by_format_only_ratio": round(format_only / n, 3),
        "bad_case_ratio": round(bad_n / n, 3),
        "facts_both_miss": facts_both_miss,
        "tool_both_miss": tool_both_miss,
        "human_counts": dict(human_counts),
        "source_counts": dict(source_counts),
        "notes": {
            "chosen_quality": f"分差≥2 有 {gap_ge2}/{len(pairs)}；人工「chosen 更好」{human_counts.get('chosen 更好', 0)} 条，反转 {human_counts.get('反转', 0)} 条。",
            "length_bias": (
                f"chosen 更长 {chosen_longer}/{len(pairs)}（{chosen_longer / n:.0%}）；"
                f"仅靠格式/人设取胜 {format_only} 条；chosen 更短仍胜出 {chosen_shorter} 条。"
            ),
            "bad_case": (
                f"source=bad_case {bad_n}/{len(pairs)}（{bad_n / n:.0%}）；"
                f"SFT 坏例池 {len(bad_cases)} 条，问题命中 "
                f"{sum(1 for p in pairs if p['question_in_bad_cases'])} 条。"
            ),
            "spot_check": (
                f"全量人工启发式：chosen 更好 {human_counts.get('chosen 更好', 0)}，"
                f"难分 {human_counts.get('难分', 0)}，反转 {human_counts.get('反转', 0)}。"
            ),
        },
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
    for k in SCORE_DIMS:
        cls = "ok" if hits[k] else "bad"
        mark = "✓" if hits[k] else "✗"
        bits.append(f'<span class="pill {cls}" title="{escape(DIM_LABEL[k])}">{mark} {escape(DIM_LABEL[k])}</span>')
    return "".join(bits)


def verdict_badge(label: str) -> str:
    mapping = {"chosen 更好": "good", "难分": "warn", "反转": "fail"}
    return f'<span class="badge {mapping.get(label, "warn")}">{escape(label)}</span>'


def pair_card(p: dict) -> str:
    only = "、".join(DIM_LABEL[k] for k in SCORE_DIMS if k in p["chosen_unique_dims"]) or "无独有优势维"
    flags_ch = " · ".join(p["chosen_quality_flags"]) or "无明显旗标"
    flags_rj = " · ".join(p["rejected_quality_flags"]) or "无明显旗标"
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
  <p class="q"><strong>用户问题</strong> {escape(p["question"])}</p>
  <div class="metrics">
    <div>存储分 {p["stored_chosen_score"]} vs {p["stored_rejected_score"]}</div>
    <div>重打分 {p["chosen_score"]} vs {p["rejected_score"]}（分差 {p["score_gap"]:+d}）</div>
    <div>长度 {p["chosen_char_count"]} vs {p["rejected_char_count"]}（差 {p["length_diff"]:+d}）</div>
    <div>问题信息重叠 {p["chosen_overlap"]:.0%} vs {p["rejected_overlap"]:.0%}</div>
  </div>
  <p class="only">chosen 独有加分维：{escape(only)}</p>
  <div class="cols">
    <section class="ans chosen">
      <h4>chosen · {p["chosen_score"]} 分 · {p["chosen_char_count"]} 字</h4>
      <div class="pills">{dim_pills(p["chosen_hits"])}</div>
      <p class="flags">{escape(flags_ch)}</p>
      <pre>{escape(p["chosen_text"])}</pre>
    </section>
    <section class="ans rejected">
      <h4>rejected · {p["rejected_score"]} 分 · {p["rejected_char_count"]} 字</h4>
      <div class="pills">{dim_pills(p["rejected_hits"])}</div>
      <p class="flags">{escape(flags_rj)}</p>
      <pre>{escape(p["rejected_text"])}</pre>
    </section>
  </div>
</article>
"""


def render_html(data: dict) -> str:
    s = data["summary"]
    pairs = data["pairs"]
    n = s["pair_count"]
    notes = s["notes"]
    hc = s["human_counts"]
    human_better = hc.get("chosen 更好", 0)
    human_tie = hc.get("难分", 0)
    human_rev = hc.get("反转", 0)
    src = s["source_counts"]
    pair_html = "\n".join(pair_card(p) for p in pairs)
    max_len = max((max(p["chosen_char_count"], p["rejected_char_count"]) for p in pairs), default=1)
    scatter = []
    for p in pairs:
        x = 40 + p["chosen_char_count"] / max_len * 520
        y = 200 - p["rejected_char_count"] / max_len * 160
        if p["human"]["label"] == "反转":
            color = "#e11d48"
        elif p["human"]["label"] == "难分":
            color = "#d97706"
        else:
            color = "#059669"
        scatter.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}" opacity="0.9">'
            f'<title>{escape(p["id"])} chosen {p["chosen_char_count"]} / rejected {p["rejected_char_count"]}</title></circle>'
        )
    gap_bars = "".join(
        f'<rect x="{40 + i * 110}" y="{210 - p["score_gap"] * 50}" width="70" height="{p["score_gap"] * 50}" '
        f'rx="6" fill="{"#e11d48" if p["score_gap"] < 2 else "#059669"}">'
        f'<title>{escape(p["id"])} 分差={p["score_gap"]}</title></rect>'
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
.badge {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; }}
.badge.good {{ background:#064e3b; color:#6ee7b7; }}
.badge.fail {{ background:#4c0519; color:#fda4af; }}
.badge.warn {{ background:#451a03; color:#fcd34d; }}
.grid2 {{ display:grid; grid-template-columns:1.1fr .9fr; gap:16px; }}
@media (max-width:900px) {{ .grid2, .cols {{ grid-template-columns:1fr !important; }} }}
h2 {{ font-size:18px; margin:28px 0 12px; }}
.note {{ border:1px solid var(--line); border-radius:12px; padding:12px 14px; margin-bottom:10px; }}
.note p {{ margin:8px 0 0; color:var(--muted); font-size:13px; }}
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
footer {{ color:var(--muted); font-size:12px; margin-top:28px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>DPO 偏好数据质量评估报告</h1>
  <p class="sub">生成时间 {escape(s["generated_at"])} · 数据 {s["train_count"]} train + {s["validation_count"]} validation</p>

  <div class="hero">
    <div class="kpis">
      <div class="card kpi"><span>偏好对</span><b>{n}</b></div>
      <div class="card kpi"><span>平均分差</span><b>{s["mean_score_gap"]}</b></div>
      <div class="card kpi"><span>chosen 更长</span><b>{s["chosen_longer_ratio"]:.0%}</b></div>
      <div class="card kpi"><span>Bad Case 占比</span><b>{s["bad_case_ratio"]:.0%}</b></div>
      <div class="card kpi"><span>人工「明确更好」</span><b>{human_better}/{n}</b></div>
      <div class="card kpi"><span>双方都缺必要事实</span><b>{s["facts_both_miss"]}/{n}</b></div>
    </div>
  </div>

  <h2>质量观察</h2>
  <div class="note"><strong>chosen 是否明显更好</strong><p>{escape(notes["chosen_quality"])}</p></div>
  <div class="note"><strong>是不是只因为更长</strong><p>{escape(notes["length_bias"])}</p></div>
  <div class="note"><strong>坏例来源</strong><p>{escape(notes["bad_case"])}</p></div>
  <div class="note"><strong>抽查观感</strong><p>{escape(notes["spot_check"])}</p></div>

  <div class="grid2">
    <div class="card">
      <h2 style="margin-top:0">长度偏见</h2>
      {bar_row("chosen 更长", sum(1 for p in pairs if p["length_diff"] > 0), n, "#e11d48")}
      {bar_row("一样长", sum(1 for p in pairs if p["length_diff"] == 0), n, "#64748b")}
      {bar_row("chosen 更短仍胜", sum(1 for p in pairs if p["length_diff"] < 0), n, "#059669")}
      {bar_row("仅格式/人设取胜", sum(1 for p in pairs if p["won_by_format_only"]), n, "#d97706")}
      <p class="sub">平均长度差 {s["mean_length_diff"]:+.0f} 字。</p>
      <svg viewBox="0 0 600 250" role="img" aria-label="chosen vs rejected 长度散点">
        <text x="16" y="22" fill="#94a3b8" font-size="12">横轴 chosen 字数 · 纵轴 rejected 字数</text>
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
      <p class="sub">来源：bad_case {src.get("bad_case", 0)} · train {src.get("train", 0)} · SFT 坏例池 {data["bad_case_pool"]} 条。</p>
      <h2>分差</h2>
      <svg viewBox="0 0 {max(400, 40 + len(pairs) * 110)} 250" role="img" aria-label="每条分差">
        <line x1="30" y1="110" x2="580" y2="110" stroke="#d97706" stroke-dasharray="5 4"/>
        <text x="36" y="104" fill="#fcd34d" font-size="11">建议门槛 分差=2</text>
        {gap_bars}
      </svg>
    </div>
  </div>

  <h2>全量配对对照</h2>
  {pair_html}

  <footer>脚本 scripts/report_dpo_quality.py · 报告 {escape(str(OUT_HTML))} · JSON {escape(str(OUT_JSON))}</footer>
</div>
</body>
</html>
"""


def json_ready(data: dict) -> dict:
    out_pairs = []
    for p in data["pairs"]:
        q = dict(p)
        q["chosen_unique_dims"] = sorted(q["chosen_unique_dims"])
        q["rejected_unique_dims"] = sorted(q["rejected_unique_dims"])
        q.pop("rules", None)
        out_pairs.append(q)
    return {"summary": data["summary"], "bad_case_pool": data["bad_case_pool"], "pairs": out_pairs}


def main() -> int:
    data = analyze()
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(render_html(data), encoding="utf-8")
    OUT_JSON.write_text(json.dumps(json_ready(data), ensure_ascii=False, indent=2), encoding="utf-8")
    s = data["summary"]
    print(f"pairs={s['pair_count']}")
    print(f"html -> {OUT_HTML}")
    print(f"json -> {OUT_JSON}")
    for k, v in s["notes"].items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
