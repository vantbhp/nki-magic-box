#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parse AWS Neuron Profiler (.ntff / JSON summary) and enforce SBUF Spill == 0 B."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def load_profile_summary(input_path: Path, neff_path: Path | None) -> dict[str, Any]:
    if input_path.suffix.lower() == ".json":
        return dict(json.loads(input_path.read_text(encoding="utf-8")))

    profiler_bin = shutil.which("neuron-profile")
    if profiler_bin is None:
        raise RuntimeError(
            "neuron-profile CLI not installed on host; export JSON summary on Neuron host "
            "with `neuron-profile view -n <neff> -s <ntff> --output-format json`."
        )
    if neff_path is None:
        raise ValueError("--neff is required when parsing a raw .ntff trace file.")

    proc = subprocess.run(
        [
            profiler_bin,
            "view",
            "-n",
            str(neff_path),
            "-s",
            str(input_path),
            "--output-format",
            "json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"neuron-profile failed ({proc.returncode}): {proc.stderr.strip()}")
    return dict(json.loads(proc.stdout))


def _nested_lookup(data: dict[str, Any], candidate_keys: tuple[str, ...]) -> float | None:
    """Recursively search dictionary for the first numeric matching key."""
    for key in candidate_keys:
        if key in data and isinstance(data[key], (int, float)):
            return float(data[key])
    for value in data.values():
        if isinstance(value, dict):
            found = _nested_lookup(value, candidate_keys)
            if found is not None:
                return found
    return None


def extract_profile_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    spill_val = _nested_lookup(
        summary,
        ("sbuf_spill_bytes", "spill_size_bytes", "total_spill_bytes", "spilled_bytes"),
    )
    return {
        "sbuf_spill_bytes": int(spill_val) if spill_val is not None else None,
        "total_time_ms": _nested_lookup(summary, ("total_time_ms", "execution_time_ms", "duration_ms")),
        "tensor_engine_util_pct": _nested_lookup(
            summary, ("tensor_engine_active_time_percent", "tensor_engine_util_pct")
        ),
        "vector_engine_util_pct": _nested_lookup(
            summary, ("vector_engine_active_time_percent", "vector_engine_util_pct")
        ),
        "scalar_engine_util_pct": _nested_lookup(
            summary, ("scalar_engine_active_time_percent", "scalar_engine_util_pct")
        ),
        "dma_active_util_pct": _nested_lookup(
            summary, ("dma_active_time_percent", "dma_util_pct")
        ),
        "hbm_bandwidth_gb_s": _nested_lookup(
            summary, ("hbm_bandwidth_gb_s", "hbm_bw_gb_s")
        ),
        "mfu_pct": _nested_lookup(summary, ("mfu_percent", "mfu_pct")),
        "mbu_pct": _nested_lookup(summary, ("mbu_percent", "mbu_pct")),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Neuron Profiler .ntff / JSON export and enforce 0 B SBUF spill."
    )
    parser.add_argument("profile_path", type=Path, help="Path to .ntff or JSON profile summary.")
    parser.add_argument("--neff", type=Path, default=None, help="Associated .neff path (for .ntff).")
    parser.add_argument(
        "--max-sbuf-spill-bytes",
        type=int,
        default=0,
        help="Maximum permitted SBUF spill in bytes (default: 0).",
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Do not exit non-zero on SBUF spill threshold violation.",
    )
    args = parser.parse_args(argv)

    if not args.profile_path.is_file():
        print(f"[parse_neuron_profile] ERROR: File not found: {args.profile_path}", file=sys.stderr)
        return 2

    try:
        raw_summary = load_profile_summary(args.profile_path, args.neff)
    except Exception as exc:  # noqa: BLE001
        print(f"[parse_neuron_profile] ERROR: {exc}", file=sys.stderr)
        return 2

    metrics = extract_profile_metrics(raw_summary)
    spill = metrics["sbuf_spill_bytes"]
    spill_ok = spill is not None and spill <= args.max_sbuf_spill_bytes
    report = {
        "profile_path": str(args.profile_path),
        "max_sbuf_spill_bytes": args.max_sbuf_spill_bytes,
        "sbuf_spill_zero_passed": spill_ok,
        "metrics": metrics,
    }
    print(json.dumps(report, indent=2))
    if not spill_ok and not args.warn_only:
        print(
            f"[parse_neuron_profile] FAIL: sbuf_spill_bytes={spill} "
            f"(budget <= {args.max_sbuf_spill_bytes} B)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
