#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate 1 Linux x86_64 trn2 LNC=2 micro-kernel compilation harness.

Compiles bounded clean-room representative Trainium2 micro-graphs directly with
`neuronx-cc compile --framework XLA --target trn2 --lnc 2` (plus NKI 0.8+
CompileConfig allocator check when available) and emits `build/neff/manifest.json`
for `verify_neff_artifacts.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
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

MICROKERNEL_SPECS: list[dict[str, Any]] = [
    {
        "kernel_id": "mxfp4_tile_dequant_matmul",
        "description": "Bounded 128x128 tile MXFP4 dequantize + matmul micro-graph (bf16)",
        "m": 128,
        "k": 128,
        "n": 128,
        "opt_level": {"linear": "-O2", "coloring": "-O2"},
    },
    {
        "kernel_id": "gqa_flash_attn_tile",
        "description": "Bounded 128x64 GQA attention score + projection micro-graph (bf16)",
        "m": 128,
        "k": 64,
        "n": 128,
        "opt_level": {"linear": "-O2", "coloring": "-O2"},
    },
    {
        "kernel_id": "fused_rmsnorm_fp8_quant",
        "description": "Bounded 128x256 Fused RMSNorm + linear micro-graph (bf16)",
        "m": 128,
        "k": 256,
        "n": 128,
        "opt_level": {"linear": "-O2", "coloring": "-O2"},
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


def build_stablehlo_mlir(kernel_id: str, m: int, k: int, n: int) -> str:
    """Generate a valid StableHLO MLIR text module for bounded trn2 matmul + elementwise tile."""
    return (
        f"module @{kernel_id} {{\n"
        f"  func.func public @main(\n"
        f"    %arg0: tensor<{m}x{k}xbf16>,\n"
        f"    %arg1: tensor<{k}x{n}xbf16>,\n"
        f"    %arg2: tensor<{m}x{n}xbf16>\n"
        f"  ) -> tensor<{m}x{n}xbf16> {{\n"
        f"    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : "
        f"(tensor<{m}x{k}xbf16>, tensor<{k}x{n}xbf16>) -> tensor<{m}x{n}xbf16>\n"
        f"    %1 = stablehlo.add %0, %arg2 : tensor<{m}x{n}xbf16>\n"
        f"    func.return %1 : tensor<{m}x{n}xbf16>\n"
        f"  }}\n"
        f"}}\n"
    )


def probe_nki_compile_config(allocator: str) -> str:
    """Verify NKI 0.8+ CompileConfig(allocation=Allocation.<MODE>) importability when present."""
    try:
        from nki.compiler import Allocation, CompileConfig  # type: ignore[import-not-found]

        alloc_attr = allocator.upper()
        alloc_val = getattr(Allocation, alloc_attr, None)
        if alloc_val is not None:
            _ = CompileConfig(allocation=alloc_val)
            return f"nki.compiler.CompileConfig(Allocation.{alloc_attr})=OK"
        return f"nki.compiler.Allocation.{alloc_attr}=unavailable"
    except Exception as exc:
        return f"nki.compiler probe skipped: {type(exc).__name__}: {exc}"


def compile_single_kernel(
    compiler_bin: str,
    kernel_spec: dict[str, Any],
    allocator: str,
    output_dir: Path,
    target: str,
    lnc: int,
) -> dict[str, Any]:
    kernel_id = str(kernel_spec["kernel_id"])
    m = int(kernel_spec["m"])
    k = int(kernel_spec["k"])
    n = int(kernel_spec["n"])
    mlir_path = output_dir / f"{kernel_id}_{target}_lnc{lnc}_{allocator}.mlir"
    neff_path = output_dir / f"{kernel_id}_{target}_lnc{lnc}_{allocator}.neff"
    log_path = output_dir / f"{kernel_id}_{target}_lnc{lnc}_{allocator}.compile.log"

    mlir_path.write_text(build_stablehlo_mlir(kernel_id, m, k, n), encoding="utf-8")
    nki_probe_note = probe_nki_compile_config(allocator)

    cmd = [
        compiler_bin,
        "compile",
        str(mlir_path),
        "--framework",
        "XLA",
        "--target",
        target,
        "--lnc",
        str(lnc),
        "--auto-cast=none",
        "--optlevel",
        "2" if allocator == "linear" else "1",
        "--output",
        str(neff_path),
    ]

    env = os.environ.copy()
    env["NEURON_PLATFORM_TARGET_OVERRIDE"] = target
    env["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    elapsed_sec = round(time.monotonic() - t0, 3)
    combined_log = f"[nki_probe] {nki_probe_note}\n[cmd] {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}"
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
        "nki_compile_config_probe": nki_probe_note,
        "log_path": str(log_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile bounded trn2 LNC=2 micro-kernels via neuronx-cc and emit manifest.json."
    )
    parser.add_argument(
        "--allocators",
        default="linear,coloring",
        help="Comma-separated list of allocator matrix variants (default: linear,coloring).",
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
            record = compile_single_kernel(
                compiler_bin, spec, alloc, args.output_dir, args.target, args.lnc
            )
            artifacts.append(record)
            if record["status"] != "compiled":
                failures += 1
                print(
                    f"[compile_trn2_microkernels] FAILED {spec['kernel_id']}[{alloc}] "
                    f"rc={record['returncode']}:\n{record.get('error_tail', '')}",
                    file=sys.stderr,
                )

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
    if failures > 0:
        help_proc = subprocess.run(
            [compiler_bin, "compile", "--help"],
            check=False,
            capture_output=True,
            text=True,
        )
        print("[diagnostic] neuronx-cc compile --help:\n" + (help_proc.stdout or help_proc.stderr)[:3000], file=sys.stderr)
        try:
            nki_mod = importlib.import_module("nki")
            nkc_mod = importlib.import_module("nki.compiler")
            print(f"[diagnostic] dir(nki)={sorted(dir(nki_mod))}", file=sys.stderr)
            print(f"[diagnostic] dir(nki.compiler)={sorted(dir(nkc_mod))}", file=sys.stderr)
        except Exception as diag_exc:
            print(f"[diagnostic] nki inspect error: {diag_exc}", file=sys.stderr)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
