"""Call an OpenAI-compatible vLLM endpoint for final_test prompts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    from .pipeline_utils import iter_jsonl, resolve_root
except ImportError:  # pragma: no cover - supports direct script execution
    from pipeline_utils import iter_jsonl, resolve_root  # type: ignore[no-redef]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--prompts", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def endpoint(base_url: str) -> str:
    return base_url.rstrip("/") + "/chat/completions"


def request_completion(url: str, payload: dict[str, Any], timeout: float, retries: int) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:  # noqa: S310 - endpoint is user-configured
                return json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"API request failed after {retries + 1} attempts: {last_error}") from last_error


def extract_prediction(response: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError(f"API response has no choices: {response}")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError(f"API response has no message: {response}")
    content = message.get("content")
    tool_calls = message.get("tool_calls")
    if isinstance(content, str) and content.strip():
        prediction = content.strip()
    elif tool_calls:
        prediction = json.dumps({"tool_calls": tool_calls}, ensure_ascii=False)
    else:
        prediction = json.dumps(message, ensure_ascii=False)
    return prediction, message


def main() -> int:
    args = parse_args()
    root = resolve_root(args.project_root)
    prompts_path = (args.prompts or root / "data" / "processed" / "final_test_prompts.jsonl").resolve()
    rows = list(iter_jsonl(prompts_path))
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        rows = rows[: args.limit]
    url = endpoint(args.base_url)
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for line_number, row in rows:
        payload = {
            "model": args.model,
            "messages": row["messages"],
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
        }
        if row.get("tools"):
            payload["tools"] = row["tools"]
            payload["tool_choice"] = "auto"
        if args.dry_run:
            print(json.dumps({"url": url, "payload": payload}, ensure_ascii=False, indent=2))
            break
        response = request_completion(url, payload, args.timeout, args.retries)
        prediction, message = extract_prediction(response)
        results.append(
            {
                "seed_id": row["seed_id"],
                "prediction": prediction,
                "tool_calls": message.get("tool_calls"),
                "api_model": response.get("model"),
                "source_line": line_number,
            }
        )
        print(f"[{len(results)}/{len(rows)}] {row['seed_id']}")

    if not args.dry_run:
        with output_path.open("w", encoding="utf-8", newline="\n") as handle:
            for result in results:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"Wrote {len(results)} predictions to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
