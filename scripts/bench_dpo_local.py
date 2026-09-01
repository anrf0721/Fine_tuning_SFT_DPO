#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
```
                里程碑六 DPO 服务压测：吞吐 + 延迟 + 分档并发 + SLA

```

================================================================================

一、 核心逻辑与流程

1. 对已启动的 FastAPI 服务 POST /v1/chat/stream，解析 SSE token 事件。
2. 每档并发 conc in 1,2,4,8,... 发固定条数请求，输入文本相同。
3. 统计 Output tok/s、Request/s、avg latency、TTFT、TPOT、P95/P99、成功率。
4. 对照 SLA（默认 P99 TTFT<0.5s、P99 总延迟<8s）选出满足 SLA 的最大并发。


# ================================================================================
二、 验收对应

* 吞吐指标：output_token_throughput、request_throughput
* 延迟指标：avg_latency、avg_ttft、avg_tpot、p95/p99
* 分档找到甜点区间与饱和点


# ================================================================================
三、 最终返回的输出

* data/processed/dpo_bench_local.json
* stdout 表格

用法：
    python scripts/serve_dpo_local.py
    python scripts/bench_dpo_local.py --requests 8 --max-concurrency 4
    python scripts/eval_dpo_local.py --bench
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


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    k = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
    return ys[k]


def parse_sse(buf: str) -> tuple[str, int, float | None]:
    """从 SSE 文本还原回复、输出 token 数（按可见增量次数近似）、首 token 秒数占位。"""
    text = ""
    n_delta = 0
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
            n_delta += 1
        if event == "done" and data.get("reply"):
            text = data["reply"]
    return text, n_delta, None


async def one_request(client, url: str, timeout: float) -> dict[str, Any]:
    import httpx

    t0 = time.perf_counter()
    ttft = None
    out_chars = 0
    n_delta = 0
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
                if ttft is None and "event: token" in chunk:
                    ttft = now - t0
                text, deltas, _ = parse_sse(buf)
                if deltas:
                    n_delta = deltas
                    out_chars = len(text)
            ok = resp.status_code == 200 and out_chars > 0
            if not ok:
                err = f"http {resp.status_code}"
    except Exception as exc:  # noqa: BLE001
        err = str(exc)
    t1 = time.perf_counter()
    latency = t1 - t0
    if ttft is None:
        ttft = latency
    out_tokens = max(1, n_delta) if ok else 0
    tpot = (latency - ttft) / out_tokens if ok and out_tokens else 0.0
    return {
        "ok": ok,
        "error": err,
        "latency": latency,
        "ttft": ttft,
        "tpot": tpot,
        "out_tokens": out_tokens,
        "out_chars": out_chars,
    }


async def run_level(url: str, conc: int, n_req: int, timeout: float) -> dict[str, Any]:
    import httpx

    sem = asyncio.Semaphore(conc)
    results: list[dict[str, Any]] = []

    async with httpx.AsyncClient() as client:
        async def wrapped():
            async with sem:
                return await one_request(client, url, timeout)

        t0 = time.perf_counter()
        results = await asyncio.gather(*[wrapped() for _ in range(n_req)])
        wall = time.perf_counter() - t0

    ok_rows = [r for r in results if r["ok"]]
    lat = [r["latency"] for r in ok_rows]
    ttft = [r["ttft"] for r in ok_rows]
    tpot = [r["tpot"] for r in ok_rows]
    tokens = sum(r["out_tokens"] for r in ok_rows)
    n_ok = len(ok_rows)
    return {
        "concurrency": conc,
        "requests": n_req,
        "success": n_ok,
        "success_rate": round(n_ok / n_req, 4) if n_req else 0.0,
        "wall_s": round(wall, 4),
        "request_throughput_rps": round(n_ok / wall, 4) if wall else 0.0,
        "output_token_throughput_tps": round(tokens / wall, 4) if wall else 0.0,
        "avg_latency_s": round(sum(lat) / n_ok, 4) if n_ok else None,
        "p95_latency_s": round(_percentile(lat, 95), 4) if n_ok else None,
        "p99_latency_s": round(_percentile(lat, 99), 4) if n_ok else None,
        "avg_ttft_s": round(sum(ttft) / n_ok, 4) if n_ok else None,
        "p95_ttft_s": round(_percentile(ttft, 95), 4) if n_ok else None,
        "p99_ttft_s": round(_percentile(ttft, 99), 4) if n_ok else None,
        "avg_tpot_s": round(sum(tpot) / n_ok, 4) if n_ok else None,
        "errors": [r["error"] for r in results if not r["ok"]][:5],
    }


def meet_sla(row: dict[str, Any], sla_ttft: float, sla_lat: float) -> bool:
    if (row.get("success_rate") or 0) < 0.99:
        return False
    if row.get("p99_ttft_s") is None or row.get("p99_latency_s") is None:
        return False
    return row["p99_ttft_s"] <= sla_ttft and row["p99_latency_s"] <= sla_lat


def find_sweet(rows: list[dict[str, Any]], sla_ttft: float, sla_lat: float) -> dict[str, Any]:
    sla_ok = [r for r in rows if meet_sla(r, sla_ttft, sla_lat)]
    peak = max(rows, key=lambda r: r.get("output_token_throughput_tps") or 0) if rows else {}
    sat = None
    prev_tps = 0.0
    for r in rows:
        tps = r.get("output_token_throughput_tps") or 0.0
        p99 = r.get("p99_latency_s") or 0.0
        if prev_tps and (tps < prev_tps * 0.97 or p99 > sla_lat):
            sat = r["concurrency"]
            break
        prev_tps = tps
    return {
        "max_concurrency_meeting_sla": sla_ok[-1]["concurrency"] if sla_ok else None,
        "peak_throughput_concurrency": peak.get("concurrency"),
        "saturation_concurrency": sat,
    }


async def amain(args: argparse.Namespace) -> dict[str, Any]:
    url = args.url.rstrip("/") + "/v1/chat/stream"
    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    concs = [c for c in concs if c <= args.max_concurrency]
    rows = []
    for c in concs:
        print(f"压测档 concurrency={c} requests={args.requests}")
        row = await run_level(url, c, args.requests, args.timeout)
        rows.append(row)
        print(
            f"  rps={row['request_throughput_rps']} tok/s={row['output_token_throughput_tps']} "
            f"avg_lat={row['avg_latency_s']} p99_ttft={row['p99_ttft_s']} ok={row['success_rate']}"
        )
    summary = find_sweet(rows, args.sla_p99_ttft, args.sla_p99_latency)
    report = {
        "url": url,
        "prompt": PROMPT,
        "requests_per_level": args.requests,
        "sla": {"p99_ttft_s": args.sla_p99_ttft, "p99_latency_s": args.sla_p99_latency, "success_rate": 0.99},
        "levels": rows,
        **summary,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== M6 压测汇总 ===")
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
    parser.add_argument("--max-concurrency", type=int, default=4, help="3060 默认截到 4；完整梯子加大此值")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--sla-p99-ttft", type=float, default=0.5)
    parser.add_argument("--sla-p99-latency", type=float, default=8.0)
    args = parser.parse_args()
    asyncio.run(amain(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
