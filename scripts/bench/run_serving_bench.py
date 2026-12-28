#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Gate 2 serving benchmark runner (Cold / Warm / Steady-State, 16-chip normalized)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 3)
    weight = rank - lo
    return round(ordered[lo] * (1.0 - weight) + ordered[hi] * weight, 3)


def load_prompts(suite_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in suite_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(dict(json.loads(line)))
    return rows


async def run_streaming_request(
    client: httpx.AsyncClient,
    gateway_url: str,
    model: str,
    prompt_item: dict[str, Any],
    max_tokens: int,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if prompt_item.get("system"):
        messages.append({"role": "system", "content": str(prompt_item["system"])})
    messages.append({"role": "user", "content": str(prompt_item["prompt"])})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    t_start = time.monotonic()
    t_first_token: float | None = None
    output_tokens = 0
    chunk_count = 0

    async with client.stream(
        "POST",
        f"{gateway_url.rstrip('/')}/v1/chat/completions",
        json=payload,
        timeout=180.0,
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            raw = line.removeprefix("data:").strip()
            if raw == "[DONE]":
                break
            event = json.loads(raw)
            usage = event.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                output_tokens = int(usage["completion_tokens"])
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if t_first_token is None:
                        t_first_token = time.monotonic()
                    chunk_count += 1

    t_end = time.monotonic()
    effective_tokens = output_tokens if output_tokens > 0 else chunk_count
    total_sec = max(1e-6, t_end - t_start)
    ttft_ms = (t_first_token - t_start) * 1000.0 if t_first_token is not None else total_sec * 1000.0
    decode_sec = max(1e-6, t_end - (t_first_token or t_start))
    tpot_ms = (decode_sec * 1000.0 / max(1, effective_tokens - 1)) if effective_tokens > 1 else None
    tok_s_user = effective_tokens / total_sec

    return {
        "prompt_id": prompt_item["prompt_id"],
        "output_tokens": effective_tokens,
        "ttft_ms": round(ttft_ms, 3),
        "tpot_ms": round(tpot_ms, 3) if tpot_ms is not None else None,
        "total_sec": round(total_sec, 4),
        "tok_s_user": round(tok_s_user, 3),
    }


async def run_phase(
    client: httpx.AsyncClient,
    gateway_url: str,
    model: str,
    prompts: list[dict[str, Any]],
    concurrency: int,
    max_tokens: int,
    physical_chips: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)

    async def _bounded(item: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            return await run_streaming_request(client, gateway_url, model, item, max_tokens)

    t0 = time.monotonic()
    results = await asyncio.gather(*[_bounded(p) for p in prompts])
    wall_sec = max(1e-6, time.monotonic() - t0)

    total_out_tokens = sum(int(r["output_tokens"]) for r in results)
    agg_tok_s = total_out_tokens / wall_sec
    tok_s_per_chip = agg_tok_s / max(1, physical_chips)

    ttfts = [float(r["ttft_ms"]) for r in results]
    tpots = [float(r["tpot_ms"]) for r in results if r["tpot_ms"] is not None]
    user_rates = [float(r["tok_s_user"]) for r in results]

    return {
        "concurrency": concurrency,
        "requests": len(results),
        "wall_seconds": round(wall_sec, 3),
        "total_output_tokens": total_out_tokens,
        "aggregate_tok_s": round(agg_tok_s, 3),
        "tok_s_per_physical_chip": round(tok_s_per_chip, 3),
        "physical_chips_denominator": physical_chips,
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p90_ms": percentile(ttfts, 90),
        "tpot_p50_ms": percentile(tpots, 50),
        "tpot_p90_ms": percentile(tpots, 90),
        "tok_s_per_user_p50": percentile(user_rates, 50),
        "tok_s_per_user_p90": percentile(user_rates, 90),
    }


async def execute_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    prompts = load_prompts(args.suite)
    if not prompts:
        raise ValueError(f"Prompt suite is empty: {args.suite}")

    async with httpx.AsyncClient() as client:
        # Phase 1: Cold (single first request)
        cold_phase = await run_phase(
            client, args.gateway_url, args.model, prompts[:1], 1, args.max_tokens, args.physical_chips
        )
        # Phase 2: Warm (single stream post-cold)
        warm_prompts = prompts[1:3] if len(prompts) >= 3 else prompts[:1]
        warm_phase = await run_phase(
            client, args.gateway_url, args.model, warm_prompts, 1, args.max_tokens, args.physical_chips
        )
        # Phase 3: Steady-state across requested concurrency levels
        steady_phases: dict[str, Any] = {}
        for conc in args.concurrencies:
            batch = [prompts[i % len(prompts)] for i in range(max(conc, len(prompts)))]
            steady_phases[f"C{conc}"] = await run_phase(
                client, args.gateway_url, args.model, batch, conc, args.max_tokens, args.physical_chips
            )

    baseline_ref: dict[str, Any] | None = None
    if args.baselines.is_file():
        baseline_ref = dict(json.loads(args.baselines.read_text(encoding="utf-8")))

    return {
        "schema_version": "1.0",
        "measured_utc": datetime.now(UTC).isoformat(),
        "gateway_url": args.gateway_url,
        "model": args.model,
        "physical_chips": args.physical_chips,
        "phases": {
            "cold": cold_phase,
            "warm": warm_phase,
            "steady_state": steady_phases,
        },
        "external_reference_baselines_path": str(args.baselines),
        "external_reference_loaded": baseline_ref is not None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Gate 2 Cold/Warm/Steady-State serving benchmark normalized over 16 chips."
    )
    parser.add_argument("--gateway-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("benchmarks/suites/gate2_deterministic_prompts.jsonl"),
    )
    parser.add_argument(
        "--baselines",
        type=Path,
        default=Path("benchmarks/reference_baselines.json"),
    )
    parser.add_argument("--physical-chips", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--concurrencies",
        type=int,
        nargs="+",
        default=[1, 8, 16, 24],
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = asyncio.run(execute_benchmark(args))
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
