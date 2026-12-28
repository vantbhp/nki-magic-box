#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic greedy (temperature=0) Gate 2 quality & parity evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx


def load_prompt_suite(suite_path: Path) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    for line in suite_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        prompts.append(dict(json.loads(line)))
    return prompts


def token_jaccard(a: str, b: str) -> float:
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def check_expected_constraints(output_text: str, checks: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if checks.get("require_json"):
        stripped = output_text.strip()
        if stripped.startswith("```"):
            lines = [ln for ln in stripped.splitlines() if not ln.strip().startswith("```")]
            stripped = "\n".join(lines).strip()
        try:
            parsed = json.loads(stripped)
            for req_key in checks.get("json_keys", []):
                if not isinstance(parsed, dict) or req_key not in parsed:
                    failures.append(f"missing JSON key '{req_key}'")
        except json.JSONDecodeError as exc:
            failures.append(f"invalid JSON output: {exc}")

    for substr in checks.get("must_contain_any", []):
        if substr.lower() in output_text.lower():
            break
    else:
        if checks.get("must_contain_any"):
            failures.append(f"missing any of expected tokens: {checks['must_contain_any']}")

    min_chars = int(checks.get("min_chars", 8))
    if len(output_text.strip()) < min_chars:
        failures.append(f"output shorter than {min_chars} chars")

    return len(failures) == 0, failures


def query_greedy(
    client: httpx.Client,
    endpoint_url: str,
    model: str,
    prompt_item: dict[str, Any],
    seed: int,
) -> str:
    messages: list[dict[str, str]] = []
    if prompt_item.get("system"):
        messages.append({"role": "system", "content": str(prompt_item["system"])})
    messages.append({"role": "user", "content": str(prompt_item["prompt"])})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": int(prompt_item.get("max_tokens", 256)),
        "stream": False,
    }
    resp = client.post(
        f"{endpoint_url.rstrip('/')}/v1/chat/completions",
        json=payload,
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices", [])
    if not choices:
        return ""
    return str(choices[0].get("message", {}).get("content", ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run greedy temp=0 quality parity evaluation.")
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("benchmarks/suites/gate2_deterministic_prompts.jsonl"),
    )
    parser.add_argument("--candidate-url", required=True, help="Candidate gateway base URL.")
    parser.add_argument("--model", required=True, help="Model alias to evaluate.")
    parser.add_argument(
        "--baseline-file",
        type=Path,
        default=None,
        help="Optional baseline outputs JSONL ({prompt_id, output}) for parity comparison.",
    )
    parser.add_argument(
        "--save-outputs",
        type=Path,
        default=None,
        help="Optional path to save candidate outputs JSONL as future baseline.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-jaccard", type=float, default=0.75)
    args = parser.parse_args(argv)

    prompts = load_prompt_suite(args.suite)
    baseline_map: dict[str, str] = {}
    if args.baseline_file and args.baseline_file.is_file():
        for line in args.baseline_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            baseline_map[str(row["prompt_id"])] = str(row["output"])

    records: list[dict[str, Any]] = []
    passed_checks = 0
    jaccard_scores: list[float] = []

    with httpx.Client() as client:
        for item in prompts:
            pid = str(item["prompt_id"])
            output = query_greedy(client, args.candidate_url, args.model, item, args.seed)
            ok, failures = check_expected_constraints(output, item.get("expected_checks", {}))
            if ok:
                passed_checks += 1
            jacc: float | None = None
            if pid in baseline_map:
                jacc = round(token_jaccard(output, baseline_map[pid]), 4)
                jaccard_scores.append(jacc)
            records.append(
                {
                    "prompt_id": pid,
                    "category": item.get("category"),
                    "constraints_ok": ok,
                    "constraint_failures": failures,
                    "baseline_jaccard": jacc,
                    "output": output,
                }
            )

    if args.save_outputs:
        args.save_outputs.parent.mkdir(parents=True, exist_ok=True)
        with args.save_outputs.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps({"prompt_id": rec["prompt_id"], "output": rec["output"]}) + "\n")

    mean_jacc = round(sum(jaccard_scores) / len(jaccard_scores), 4) if jaccard_scores else None
    parity_ok = passed_checks == len(prompts) and (
        mean_jacc is None or mean_jacc >= args.min_jaccard
    )
    summary = {
        "suite": str(args.suite),
        "model": args.model,
        "temperature": 0.0,
        "seed": args.seed,
        "total_prompts": len(prompts),
        "constraints_passed": passed_checks,
        "baseline_compared": len(jaccard_scores),
        "mean_baseline_jaccard": mean_jacc,
        "min_jaccard_threshold": args.min_jaccard,
        "parity_ok": parity_ok,
        "results": [
            {k: v for k, v in rec.items() if k != "output"} for rec in records
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0 if parity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
