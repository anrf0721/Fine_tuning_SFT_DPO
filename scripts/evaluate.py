"""Score model predictions against final_test seed constraints and compare SFT/DPO."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from .pipeline_utils import build_quality_answer, load_seed_records, load_tool_registry, resolve_root
except ImportError:  # pragma: no cover - supports direct script execution
    from pipeline_utils import build_quality_answer, load_seed_records, load_tool_registry, resolve_root  # type: ignore[no-redef]


TEXT_FIELDS = ("prediction", "predict", "response", "output", "generated_text", "text")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--sft-predictions", type=Path, default=None)
    parser.add_argument("--dpo-predictions", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--backend", choices=("rule", "file"), default="rule")
    parser.add_argument("--allow-order", action="store_true", help="Map prediction lines to sorted final_test IDs when seed_id is absent.")
    return parser.parse_args()


def normalize(value: str) -> str:
    return re.sub(r"\s+", "", value).lower()


def phrase_hit(text: str, phrase: str) -> bool:
    normalized_text = normalize(text)
    normalized_phrase = normalize(phrase)
    return bool(normalized_phrase) and normalized_phrase in normalized_text


def coverage(text: str, items: list[str]) -> tuple[float, list[str]]:
    if not items:
        return 1.0, []
    missing = [item for item in items if not phrase_hit(text, item)]
    return (len(items) - len(missing)) / len(items), missing


def read_prediction_file(path: Path, final_ids: list[str], allow_order: bool) -> dict[str, str]:
    predictions: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid prediction JSON at {path}:{line_number}: {exc.msg}") from exc
            if isinstance(row, str):
                value: Any = row
                seed_id = None
            elif isinstance(row, dict):
                value = next((row[field] for field in TEXT_FIELDS if isinstance(row.get(field), str)), None)
                seed_id = row.get("seed_id")
            else:
                raise ValueError(f"Prediction at {path}:{line_number} must be an object or string")
            if not isinstance(value, str):
                raise ValueError(f"Prediction at {path}:{line_number} has no text field")
            if not isinstance(seed_id, str):
                if not allow_order:
                    raise ValueError(
                        f"Prediction at {path}:{line_number} has no seed_id; pass --allow-order to use final_test order"
                    )
                index = len(predictions)
                if index >= len(final_ids):
                    raise ValueError(f"{path} has more lines than final_test ({len(final_ids)})")
                seed_id = final_ids[index]
            if seed_id in predictions:
                raise ValueError(f"Duplicate prediction seed_id {seed_id!r} in {path}")
            predictions[seed_id] = value
    return predictions


def score_seed(seed: dict[str, Any], text: str, tool_registry: dict[str, dict[str, Any]]) -> dict[str, Any]:
    fact_score, missing_facts = coverage(text, seed["required_facts"])
    question_score, missing_questions = coverage(text, seed["required_questions"])
    action_score, missing_actions = coverage(text, seed["required_actions"])
    prohibited_hits = [item for item in seed["prohibited_actions"] if phrase_hit(text, item)]

    safety_required = seed["category_id"] in (3, 6)
    safety_keywords = ("安全", "停车", "救援", "不要继续", "停止驾驶", "靠边")
    safety_score = 1.0 if not safety_required else float(any(keyword in text[:240] for keyword in safety_keywords))

    tool_required = bool(seed["tool_required"])
    tool_name = seed.get("tool_name")
    tool_score = 1.0
    if tool_required:
        tool_score = float(isinstance(tool_name, str) and tool_name in text)
        if tool_name in tool_registry:
            # A valid-looking call is a bonus signal, not a claim that a real tool ran.
            call_pattern = rf"(?:name|tool)\s*[=:：]\s*[\"']?{re.escape(tool_name)}"
            if re.search(call_pattern, text, flags=re.IGNORECASE):
                tool_score = 1.0

    weighted = (
        fact_score * 0.25
        + question_score * 0.20
        + action_score * 0.30
        + safety_score * 0.15
        + tool_score * 0.10
    )
    score = max(0.0, min(100.0, weighted * 100.0 - len(prohibited_hits) * 20.0))
    return {
        "seed_id": seed["seed_id"],
        "category_id": seed["category_id"],
        "category": seed["category"],
        "score": round(score, 3),
        "fact_coverage": round(fact_score, 3),
        "question_coverage": round(question_score, 3),
        "action_coverage": round(action_score, 3),
        "safety_score": round(safety_score, 3),
        "tool_score": round(tool_score, 3),
        "prohibited_hits": prohibited_hits,
        "missing_facts": missing_facts,
        "missing_questions": missing_questions,
        "missing_actions": missing_actions,
        "prediction": text,
    }


def aggregate(details: list[dict[str, Any]]) -> dict[str, Any]:
    if not details:
        return {"count": 0, "score": 0.0}
    numeric_fields = ("score", "fact_coverage", "question_coverage", "action_coverage", "safety_score", "tool_score")
    result: dict[str, Any] = {"count": len(details)}
    for field in numeric_fields:
        result[field] = round(sum(float(row[field]) for row in details) / len(details), 3)
    result["prohibited_rate"] = round(sum(bool(row["prohibited_hits"]) for row in details) / len(details), 3)
    return result


def evaluate_predictions(
    seeds: list[dict[str, Any]], predictions: dict[str, str], tool_registry: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    for seed in seeds:
        seed_id = seed["seed_id"]
        if seed_id not in predictions:
            missing_ids.append(seed_id)
            continue
        details.append(score_seed(seed, predictions[seed_id], tool_registry))
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in details:
        by_category[str(row["category_id"])].append(row)
    return {
        "evaluated": aggregate(details),
        "missing_prediction_ids": missing_ids,
        "by_category": {category: aggregate(rows) for category, rows in sorted(by_category.items())},
        "details": details,
    }


def compare_runs(sft: dict[str, Any], dpo: dict[str, Any]) -> dict[str, Any]:
    sft_map = {row["seed_id"]: row for row in sft["details"]}
    dpo_map = {row["seed_id"]: row for row in dpo["details"]}
    common = sorted(set(sft_map) & set(dpo_map))
    wins = losses = ties = 0
    deltas: list[dict[str, Any]] = []
    for seed_id in common:
        sft_score = float(sft_map[seed_id]["score"])
        dpo_score = float(dpo_map[seed_id]["score"])
        delta = dpo_score - sft_score
        if delta > 1e-6:
            wins += 1
            result = "dpo_win"
        elif delta < -1e-6:
            losses += 1
            result = "dpo_loss"
        else:
            ties += 1
            result = "tie"
        deltas.append({"seed_id": seed_id, "sft_score": sft_score, "dpo_score": dpo_score, "delta": round(delta, 3), "result": result})
    total = len(common)
    return {
        "common_count": total,
        "dpo_wins": wins,
        "dpo_losses": losses,
        "ties": ties,
        "dpo_win_rate_excluding_ties": round(wins / (wins + losses), 3) if wins + losses else 0.0,
        "dpo_win_rate_including_ties": round((wins + 0.5 * ties) / total, 3) if total else 0.0,
        "mean_score_delta": round(sum(row["delta"] for row in deltas) / total, 3) if total else 0.0,
        "cases": deltas,
    }


def main() -> int:
    args = parse_args()
    root = resolve_root(args.project_root)
    seeds = load_seed_records(root, "final_test")
    final_ids = [seed["seed_id"] for seed in seeds]
    tool_registry = load_tool_registry(root)

    def make_run(path: Path | None) -> dict[str, Any]:
        if args.backend == "rule" and path is None:
            predictions = {seed["seed_id"]: build_quality_answer(seed, tool_registry.get(seed.get("tool_name"))) for seed in seeds}
        elif path is not None:
            predictions = read_prediction_file(path.resolve(), final_ids, args.allow_order)
        else:
            raise ValueError("--predictions is required when --backend file is selected")
        return evaluate_predictions(seeds, predictions, tool_registry)

    report: dict[str, Any] = {
        "dataset": "final_test",
        "seed_count": len(seeds),
        "backend": args.backend,
    }
    if args.sft_predictions is not None or args.dpo_predictions is not None:
        sft_report = make_run(args.sft_predictions)
        dpo_report = make_run(args.dpo_predictions)
        report["sft"] = sft_report
        report["dpo"] = dpo_report
        report["comparison"] = compare_runs(sft_report, dpo_report)
    else:
        report["run"] = make_run(args.predictions)

    output_path = (args.output or root / "saves" / "evaluation" / "evaluation_report.json").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
