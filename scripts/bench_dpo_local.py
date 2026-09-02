#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地 DPO 服务压测。

对已经启动的 FastAPI 发 POST /v1/chat/stream，按 1、2、4、8… 档并发，
统计每秒请求数、每秒输出 token、平均延迟、首 token 时间、P95/P99。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data/processed/dpo_bench_local.json"
PROMPT = "您好小P，我是鹏友。我的小鹏G6在广州，尾门感应不开，请分点说明并给出到店建议。"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[k]


def parse_sse(buf: str) -> tuple[str, int]:
    """从 SSE 文本还原完整回复，以及可见增量次数（近似输出 token 数）。"""
    text = ""
    delta_count = 0
    for block in buf.split("\n\n"):
        event = "message"
        data_lines = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if not data_lines:
            continue
        try:
            data = json.loads("\n".join(data_lines))
        except json.JSONDecodeError:
            continue
        if event == "token" and data.get("text"):
            text += data["text"]
            delta_count += 1
        if event == "done" and data.get("reply"):
            text = data["reply"]
    return text, delta_count


async def one_request(client, url: str, timeout: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    time_to_first_token = None
    out_chars = 0
    delta_count = 0
    ok = False
    err = ""
    try:
        async with client.stream(
            "POST",
            url,
            json={"message": PROMPT, "history": []},
            timeout=timeout,
        ) as resp:
            buf = ""
            async for chunk in resp.aiter_text():
                now = time.perf_counter()
                buf += chunk
                if time_to_first_token is None and "event: token" in chunk:
                    time_to_first_token = now - t0
                text, deltas = parse_sse(buf)
                if deltas:
                    delta_count = deltas
                    out_chars = len(text)
            ok = resp.status_code == 200 and out_chars > 0
            if not ok:
                err = f"http {resp.status_code}"
    except Exception as exc:  # noqa: BLE001
        err = str(exc)
    latency = time.perf_counter() - t0
    if time_to_first_token is None:
        time_to_first_token = latency
    out_tokens = max(1, delta_count) if ok else 0
    time_per_output_token = (latency - time_to_first_token) / out_tokens if ok and out_tokens else 0.0
    return {
        "ok": ok,
        "error": err,
        "latency_s": latency,
        "time_to_first_token_s": time_to_first_token,
        "time_per_output_token_s": time_per_output_token,
        "output_tokens": out_tokens,
        "output_chars": out_chars,
    }


async def run_level(url: str, concurrency: int, request_count: int, timeout: float) -> dict[str, Any]:
    import httpx

    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient() as client:
        async def wrapped():
            async with sem:
                return await one_request(client, url, timeout)

        t0 = time.perf_counter()
        results = await asyncio.gather(*[wrapped() for _ in range(request_count)])
        wall_s = time.perf_counter() - t0

    ok_rows = [r for r in results if r["ok"]]
    latencies = [r["latency_s"] for r in ok_rows]
    first_tokens = [r["time_to_first_token_s"] for r in ok_rows]
    per_tokens = [r["time_per_output_token_s"] for r in ok_rows]
    tokens = sum(r["output_tokens"] for r in ok_rows)
    success_count = len(ok_rows)
    return {
        "concurrency": concurrency,
        "requests": request_count,
        "success_count": success_count,
        "success_rate": round(success_count / request_count, 4) if request_count else 0.0,
        "wall_s": round(wall_s, 4),
        "requests_per_second": round(success_count / wall_s, 4) if wall_s else 0.0,
        "output_tokens_per_second": round(tokens / wall_s, 4) if wall_s else 0.0,
        "average_latency_s": round(sum(latencies) / success_count, 4) if success_count else None,
        "p95_latency_s": round(percentile(latencies, 95), 4) if success_count else None,
        "p99_latency_s": round(percentile(latencies, 99), 4) if success_count else None,
        "average_time_to_first_token_s": round(sum(first_tokens) / success_count, 4) if success_count else None,
        "p95_time_to_first_token_s": round(percentile(first_tokens, 95), 4) if success_count else None,
        "p99_time_to_first_token_s": round(percentile(first_tokens, 99), 4) if success_count else None,
        "average_time_per_output_token_s": round(sum(per_tokens) / success_count, 4) if success_count else None,
        "errors": [r["error"] for r in results if not r["ok"]][:5],
    }


def meet_sla(row: dict[str, Any], sla_first_token: float, sla_latency: float) -> bool:
    if (row.get("success_rate") or 0) < 0.99:
        return False
    if row.get("p99_time_to_first_token_s") is None or row.get("p99_latency_s") is None:
        return False
    return row["p99_time_to_first_token_s"] <= sla_first_token and row["p99_latency_s"] <= sla_latency


def find_sweet(rows: list[dict[str, Any]], sla_first_token: float, sla_latency: float) -> dict[str, Any]:
    sla_ok = [r for r in rows if meet_sla(r, sla_first_token, sla_latency)]
    peak = max(rows, key=lambda r: r.get("output_tokens_per_second") or 0) if rows else {}
    saturation = None
    prev_tps = 0.0
    for r in rows:
        tps = r.get("output_tokens_per_second") or 0.0
        p99 = r.get("p99_latency_s") or 0.0
        if prev_tps and (tps < prev_tps * 0.97 or p99 > sla_latency):
            saturation = r["concurrency"]
            break
        prev_tps = tps
    return {
        "max_concurrency_meeting_sla": sla_ok[-1]["concurrency"] if sla_ok else None,
        "peak_throughput_concurrency": peak.get("concurrency"),
        "saturation_concurrency": saturation,
    }


async def amain(args: argparse.Namespace) -> dict[str, Any]:
    url = args.url.rstrip("/") + "/v1/chat/stream"
    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    concs = [c for c in concs if c <= args.max_concurrency]
    rows = []
    for concurrency in concs:
        print(f"压测档 concurrency={concurrency} requests={args.requests}")
        row = await run_level(url, concurrency, args.requests, args.timeout)
        rows.append(row)
        print(
            f"  rps={row['requests_per_second']} tok/s={row['output_tokens_per_second']} "
            f"avg_lat={row['average_latency_s']} p99_ttft={row['p99_time_to_first_token_s']} ok={row['success_rate']}"
        )
    summary = find_sweet(rows, args.sla_p99_ttft, args.sla_p99_latency)
    report = {
        "url": url,
        "prompt": PROMPT,
        "requests_per_level": args.requests,
        "sla": {
            "p99_time_to_first_token_s": args.sla_p99_ttft,
            "p99_latency_s": args.sla_p99_latency,
            "success_rate": 0.99,
        },
        "levels": rows,
        **summary,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 压测汇总 ===")
    print(f"满足 SLA 的最大并发: {summary['max_concurrency_meeting_sla']}")
    print(f"吞吐峰值并发: {summary['peak_throughput_concurrency']}")
    print(f"饱和点并发: {summary['saturation_concurrency']}")
    print(f"报告: {OUT_PATH}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="DPO FastAPI 服务分档压测")
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--requests", type=int, default=8, help="每档请求数；生产建议 200~1000")
    parser.add_argument("--concurrencies", default="1,2,4,8,16,32,64,128")
    parser.add_argument("--max-concurrency", type=int, default=4, help="3060 默认截到 4")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--sla-p99-ttft", type=float, default=0.5)
    parser.add_argument("--sla-p99-latency", type=float, default=8.0)
    args = parser.parse_args()
    asyncio.run(amain(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
