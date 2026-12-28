#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Spot 2-minute ITN drain & overflow drill harness for NKI Magic Box gateway."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Any

import httpx


async def stream_single_request(
    client: httpx.AsyncClient,
    gateway_url: str,
    model: str,
    req_idx: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "stream": True,
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": f"Spot drain drill probe #{req_idx}: respond concisely."}
        ],
    }
    t0 = time.monotonic()
    chunks = 0
    done_seen = False
    try:
        async with client.stream(
            "POST",
            f"{gateway_url.rstrip('/')}/v1/chat/completions",
            json=payload,
            timeout=60.0,
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                return {
                    "req_idx": req_idx,
                    "ok": False,
                    "status": resp.status_code,
                    "error": body[:240],
                }
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    done_seen = True
                    break
                chunks += 1
        return {
            "req_idx": req_idx,
            "ok": done_seen or chunks > 0,
            "status": 200,
            "chunks": chunks,
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 2),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "req_idx": req_idx,
            "ok": False,
            "status": 0,
            "error": str(exc),
        }


async def run_drill(
    gateway_url: str,
    drain_trigger_url: str | None,
    model: str,
    concurrency: int,
) -> dict[str, Any]:
    async with httpx.AsyncClient() as client:
        # Phase 1: launch concurrent SSE requests
        tasks = [
            asyncio.create_task(stream_single_request(client, gateway_url, model, idx))
            for idx in range(concurrency)
        ]

        # Phase 2: inject Spot 2-min ITN trigger mid-flight if endpoint provided
        drain_injected = False
        drain_status: int | None = None
        if drain_trigger_url:
            await asyncio.sleep(0.15)
            resp = await client.post(
                drain_trigger_url,
                json={"action": "terminate", "reason": "spot_drain_drill"},
                timeout=10.0,
            )
            drain_injected = resp.status_code in (200, 202, 204)
            drain_status = resp.status_code

        results = await asyncio.gather(*tasks)

        # Phase 3: verify post-drain request continues succeeding via overflow
        post_drain = await stream_single_request(client, gateway_url, model, concurrency)

    ok_count = sum(1 for r in results if r["ok"])
    dropped = len(results) - ok_count
    return {
        "gateway_url": gateway_url,
        "concurrency": concurrency,
        "drain_injected": drain_injected,
        "drain_trigger_http_status": drain_status,
        "in_flight_completed": ok_count,
        "in_flight_dropped": dropped,
        "post_drain_ok": post_drain["ok"],
        "post_drain_result": post_drain,
        "passed": dropped == 0 and bool(post_drain["ok"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Spot ITN 2-minute drain drill.")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--drain-trigger-url",
        default=None,
        help="Optional control-plane URL to inject simulated IMDS Spot ITN mid-flight.",
    )
    parser.add_argument("--model", default="flagship")
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args(argv)

    report = asyncio.run(
        run_drill(args.gateway_url, args.drain_trigger_url, args.model, args.concurrency)
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
