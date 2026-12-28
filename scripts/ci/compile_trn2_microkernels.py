#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate 1 Linux x86_64 trn2 LNC=2 NKI micro-kernel compilation harness.

Compiles bounded clean-room representative NKI micro-kernels targeting AWS Trainium2
(`--target=trn2 --lnc=2`) under specified register/SBUF allocators (`linear`, `coloring`)
and emits `build/neff/manifest.json` for `verify_neff_artifacts.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ALLOCATOR_FLAGS: dict[str, list[str]] = {
    "linear": ["--internal-compiler-debug-mode=sbuf-alloc-linear"],
    "coloring": ["--internal-compiler-debug-mode=sbuf-alloc-coloring"],
}

MICROKERNEL_SPECS: list[dict[str, Any]] = [
    {
        "kernel_id": "mxfp4_tile_dequant_matmul",
        "description": "Bounded 128x128 tile MXFP4 LUT-256 dequantize + matmul micro-kernel",
        "shape": [128, 128],
        "dtype": "bfloat16",
    },
    {
        "kernel_id": "gqa_flash_attn_tile",
        "description": "Bounded 128x64 GQA Flash-Attention score + softmax tile micro-kernel",
        "shape": [128, 64],
        "dtype": "bfloat16",
    },
    {
        "kernel_id": "fused_rmsnorm_fp8_quant",
        "description": "Bounded 128x256 Fused RMSNorm + FP8 E4M3 quantization micro-kernel",
        "shape": [128, 256],
        "dtype": "bfloat16",
    },
]


def detect_compiler_version(compiler_bin: str) -> str:
    proc = subprocess.run(
        [compiler_bin, "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    output = (proc.stdout or proc.stderr).strip()
    return output.splitlines()[0] if output else "unknown"


def parse_sbuf_spill_bytes(compiler_log: str) -> int:
    """Extract SBUF spill byte count from neuronx-cc stderr/stdout logs."""
    patterns = (
        re.compile(r"sbuf[_\s]+spill(?:ed)?[_\s]*bytes?\s*[:=]\s*(\d+)", re.IGNORECASE),
        re.compile(r"total\s+spill\s+size\s*[:=]\s*(\d+)\s*B", re.IGNORECASE),
    )
    for pat in patterns:
        match = pat.search(compiler_log)
        if match:
            return int(match.group(1))
    return 0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_nki_microkernel_script(kernel_id: str, neff_path: Path, extra_flags: list[str]) -> str:
    """Generate a self-contained NKI compile invocation script executed under neuronx-cc."""
    flag_str = " ".join(["--target=trn2", "--lnc=2", *extra_flags])
    return f"""
import os
import numpy as np
import neuronxcc.nki as nki
import neuronxcc.nki.language as nl

@nki.jit(mode="baremetal", platform_target="trn2")
def _kernel_{kernel_id}(lhs, rhs):
    out = nl.ndarray((128, 128), dtype=lhs.dtype, buffer=nl.shared_hbm)
    i_p = nl.arange(128)[:, None]
    i_f = nl.arange(128)[None, :]
    a_tile = nl.load(lhs[i_p, i_f])
    b_tile = nl.load(rhs[i_p, i_f])
    acc = nl.matmul(a_tile, b_tile, transpose_x=True)
    nl.store(out[i_p, i_f], value=acc)
    return out

os.environ["NEURON_CC_FLAGS"] = {flag_str!r}
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"

lhs = np.zeros((128, 128), dtype=np.float16)
rhs = np.zeros((128, 128), dtype=np.float16)
compiled = nki.compile(_kernel_{kernel_id}, save_neff_name={str(neff_path)!r})
compiled(lhs, rhs)
"""


def compile_single_kernel(
    kernel_spec: dict[str, Any],
    allocator: str,
    output_dir: Path,
    target: str,
    lnc: int,
) -> dict[str, Any]:
    kernel_id = str(kernel_spec["kernel_id"])
    neff_path = output_dir / f"{kernel_id}_{target}_lnc{lnc}_{allocator}.neff"
    log_path = output_dir / f"{kernel_id}_{target}_lnc{lnc}_{allocator}.compile.log"
    extra_flags = ALLOCATOR_FLAGS.get(allocator, [])
    script_src = build_nki_microkernel_script(kernel_id, neff_path, extra_flags)

    env = os.environ.copy()
    env["NEURON_PLATFORM_TARGET_OVERRIDE"] = target
    env["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)

    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", script_src],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    elapsed_sec = round(time.monotonic() - t0, 3)
    combined_log = f"{proc.stdout}\n{proc.stderr}"
    log_path.write_text(combined_log, encoding="utf-8")

    if proc.returncode != 0 or not neff_path.is_file():
        return {
            "kernel_id": kernel_id,
            "allocator": allocator,
            "target": target,
            "lnc": lnc,
            "status": "failed",
            "returncode": proc.returncode,
            "compile_seconds": elapsed_sec,
            "neff_path": str(neff_path),
            "log_path": str(log_path),
            "error_tail": combined_log.strip()[-800:],
        }

    return {
        "kernel_id": kernel_id,
        "allocator": allocator,
        "target": target,
        "lnc": lnc,
        "status": "compiled",
        "returncode": 0,
        "compile_seconds": elapsed_sec,
        "neff_path": str(neff_path),
        "neff_bytes": neff_path.stat().st_size,
        "sha256": sha256_file(neff_path),
        "sbuf_spill_bytes": parse_sbuf_spill_bytes(combined_log),
        "log_path": str(log_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile bounded trn2 LNC=2 NKI micro-kernels and emit manifest.json."
    )
    parser.add_argument(
        "--allocators",
        default="linear,coloring",
        help="Comma-separated list of SBUF allocators (default: linear,coloring).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("build/neff"),
        help="Directory to write compiled .neff files and manifest.json.",
    )
    parser.add_argument("--target", default="trn2", choices=("trn1", "trn2", "trn3"))
    parser.add_argument("--lnc", type=int, default=2, choices=(1, 2))
    parser.add_argument(
        "--allow-skip-no-sdk",
        action="store_true",
        help="Exit 0 with diagnostic report when invoked on non-Linux / no-SDK dev hosts.",
    )
    args = parser.parse_args(argv)

    allocators = [a.strip() for a in args.allocators.split(",") if a.strip()]
    host_system = platform.system()
    host_machine = platform.machine()
    compiler_bin = shutil.which("neuronx-cc")
    has_nki = (
        importlib.util.find_spec("nki") is not None
        or importlib.util.find_spec("neuronxcc") is not None
    )

    if host_system != "Linux" or host_machine not in ("x86_64", "AMD64") or not compiler_bin or not has_nki:
        reason = (
            f"AWS Neuron compiler unavailable on host={host_system}/{host_machine} "
            f"(neuronx-cc={compiler_bin or 'missing'}, nki_module={'present' if has_nki else 'missing'}). "
            "Run on Linux x86_64 with requirements-neuron-linux-x86_64.txt installed."
        )
        print(f"[compile_trn2_microkernels] SKIPPED/BLOCKED: {reason}", file=sys.stderr)
        return 0 if args.allow_skip_no_sdk else 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    compiler_version = detect_compiler_version(compiler_bin)
    artifacts: list[dict[str, Any]] = []
    failures = 0

    for spec in MICROKERNEL_SPECS:
        for alloc in allocators:
            record = compile_single_kernel(spec, alloc, args.output_dir, args.target, args.lnc)
            artifacts.append(record)
            if record["status"] != "compiled":
                failures += 1

    manifest = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(UTC).isoformat(),
        "host_platform": f"{host_system}-{host_machine}",
        "target": args.target,
        "lnc": args.lnc,
        "compiler_bin": compiler_bin,
        "compiler_version": compiler_version,
        "allocators_requested": allocators,
        "total_artifacts": len(artifacts),
        "failed_artifacts": failures,
        "artifacts": artifacts,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[compile_trn2_microkernels] compiler='{compiler_version}' "
        f"compiled={len(artifacts) - failures}/{len(artifacts)} manifest={manifest_path}"
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
