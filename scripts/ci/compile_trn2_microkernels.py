#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate 1 Linux x86_64 trn2 LNC=2 real `@nki.jit` kernel compiler harness.

Compiles the real `@nki.jit` kernels defined in `src/nki_box/kernels/` directly through
NKI's frontend tracer -> MLIR verifier -> BIR lowering -> `neuronx-cc` `.neff` emission
with real `nki.compiler.CompileConfig` allocator selection (`Allocation.LINEAR` /
`Allocation.COLORING`), and emits `build/neff/manifest.json` for `verify_neff_artifacts.py`.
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
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from nki_box.contracts.kernel import AllocatorMode
from nki_box.kernels.attn.flash_attn_gqa_split_kv import get_flash_attn_gqa_nki_kernel
from nki_box.kernels.mxfp4.format_ocp import build_lut256_tables, quantize_to_mxfp4
from nki_box.kernels.mxfp4.trn2_fused_moe_gemm import (
    SBUF_PARTITIONS,
    get_trn2_mxfp4_nki_kernel,
)
from nki_box.kernels.norm_quant.fused_rmsnorm_quant import get_fused_rmsnorm_quant_nki_kernel
from nki_box.kernels.ssm.linear_ssm_decode import get_linear_ssm_decode_nki_kernel


@dataclass(frozen=True, slots=True)
class RealKernelCompileSpec:
    """Descriptor binding a real `@nki.jit` kernel in `src/nki_box/kernels/` to concrete inputs."""

    kernel_id: str
    kernel_source: str
    description: str
    kernel_factory: Callable[[AllocatorMode], Any]
    build_inputs: Callable[[], tuple[tuple[Any, ...], dict[str, Any]]]


def _make_mxfp4_inputs(*, use_fp8_double_row: bool, use_scalar_alu_dequant: bool) -> tuple[tuple[Any, ...], dict[str, Any]]:
    rng = np.random.default_rng(77)
    m_dim = 64
    k_dim = 256 if use_fp8_double_row else 128
    n_dim = 256
    x = rng.normal(0.0, 0.25, size=(m_dim, k_dim)).astype(np.float32)
    w_mx = quantize_to_mxfp4(rng.normal(0.0, 0.25, size=(k_dim, n_dim)).astype(np.float32))
    half_n = w_mx.packed.shape[1]
    scales_expanded = np.repeat(w_mx.scales, 32, axis=0)[:k_dim, :]
    scale_lo = np.ascontiguousarray(scales_expanded[:, :half_n].astype(np.uint32))
    scale_hi = np.ascontiguousarray(scales_expanded[:, half_n:].astype(np.uint32))
    w_packed_u32 = np.ascontiguousarray(w_mx.packed.astype(np.uint32))
    x_t_f32 = np.ascontiguousarray(x.T.astype(np.float32))
    tables = build_lut256_tables()
    lut_lo_rep = np.broadcast_to(tables.lut_lo[None, :], (SBUF_PARTITIONS, 256)).copy()
    lut_hi_rep = np.broadcast_to(tables.lut_hi[None, :], (SBUF_PARTITIONS, 256)).copy()
    lut_e8m0_rep = np.broadcast_to(tables.lut_e8m0[None, :], (SBUF_PARTITIONS, 256)).copy()
    return (
        (
            x_t_f32,
            w_packed_u32,
            scale_lo,
            scale_hi,
            lut_lo_rep,
            lut_hi_rep,
            lut_e8m0_rep,
        ),
        {
            "use_fp8_double_row": use_fp8_double_row,
            "use_scalar_alu_dequant": use_scalar_alu_dequant,
            "fp8_x_scale": 0.004 if use_fp8_double_row else 1.0,
            "fp8_w_scale": 0.004 if use_fp8_double_row else 1.0,
        },
    )


def _make_rmsnorm_quant_inputs() -> tuple[tuple[Any, ...], dict[str, Any]]:
    rng = np.random.default_rng(909)
    x = np.ascontiguousarray(rng.normal(0.0, 1.5, size=(128, 256)).astype(np.float32))
    w = rng.uniform(0.8, 1.2, size=(256,)).astype(np.float32)
    w_rep = np.broadcast_to(w[None, :], (128, 256)).copy()
    return ((x, w_rep), {"eps": 1e-6})


def _make_flash_attn_gqa_inputs() -> tuple[tuple[Any, ...], dict[str, Any]]:
    rng = np.random.default_rng(88)
    q_t = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(4, 64, 64)).astype(np.float32))
    k_t = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(2, 64, 128)).astype(np.float32))
    v = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(2, 128, 64)).astype(np.float32))
    scale = float(1.0 / np.sqrt(64.0))
    return ((q_t, k_t, v, scale), {"causal": True, "kv_block_size": 64})


def _make_linear_ssm_decode_inputs() -> tuple[tuple[Any, ...], dict[str, Any]]:
    rng = np.random.default_rng(777)
    state = np.ascontiguousarray(rng.normal(0.0, 0.1, size=(128, 128)).astype(np.float32))
    q = np.ascontiguousarray(rng.normal(0.0, 0.2, size=(128, 1)).astype(np.float32))
    k = np.ascontiguousarray(rng.normal(0.0, 0.1, size=(128, 1)).astype(np.float32))
    v = np.ascontiguousarray(rng.normal(0.0, 0.2, size=(128, 1)).astype(np.float32))
    return ((state, q, k, v, 0.95, 0.25), {})


REAL_KERNEL_SPECS: tuple[RealKernelCompileSpec, ...] = (
    RealKernelCompileSpec(
        kernel_id="trn2_mxfp4_fused_gemm_bf16",
        kernel_source="nki_box.kernels.mxfp4.trn2_fused_moe_gemm:_trn2_mxfp4_fused_gemm_kernel",
        description="Real @nki.jit MXFP4 LUT256 + BF16 TensorE GEMM (M=64, K=128, N=256)",
        kernel_factory=get_trn2_mxfp4_nki_kernel,
        build_inputs=lambda: _make_mxfp4_inputs(
            use_fp8_double_row=False, use_scalar_alu_dequant=False
        ),
    ),
    RealKernelCompileSpec(
        kernel_id="trn2_mxfp4_fused_gemm_bf16_alu",
        kernel_source="nki_box.kernels.mxfp4.trn2_fused_moe_gemm:_trn2_mxfp4_fused_gemm_kernel",
        description="Real @nki.jit MXFP4 SCALAR_ALU_U32 + BF16 TensorE GEMM (M=64, K=128, N=256)",
        kernel_factory=get_trn2_mxfp4_nki_kernel,
        build_inputs=lambda: _make_mxfp4_inputs(
            use_fp8_double_row=False, use_scalar_alu_dequant=True
        ),
    ),
    RealKernelCompileSpec(
        kernel_id="trn2_mxfp4_fused_gemm_fp8_double_row",
        kernel_source="nki_box.kernels.mxfp4.trn2_fused_moe_gemm:_trn2_mxfp4_fused_gemm_kernel",
        description="Real @nki.jit MXFP4 LUT256 + FP8 double_row TensorE GEMM (M=64, K=256, N=256)",
        kernel_factory=get_trn2_mxfp4_nki_kernel,
        build_inputs=lambda: _make_mxfp4_inputs(
            use_fp8_double_row=True, use_scalar_alu_dequant=False
        ),
    ),
    RealKernelCompileSpec(
        kernel_id="fused_rmsnorm_quant",
        kernel_source="nki_box.kernels.norm_quant.fused_rmsnorm_quant:_fused_rmsnorm_quant_kernel",
        description="Real @nki.jit Fused RMSNorm + dynamic FP8 quant in SBUF (128x256)",
        kernel_factory=get_fused_rmsnorm_quant_nki_kernel,
        build_inputs=_make_rmsnorm_quant_inputs,
    ),
    RealKernelCompileSpec(
        kernel_id="flash_attn_gqa_causal_tiled",
        kernel_source="nki_box.kernels.attn.flash_attn_gqa_split_kv:_flash_attn_gqa_split_kv_kernel",
        description="Real @nki.jit tiled multi-head GQA causal FlashAttention (H_q=4, H_kv=2, S_q=64, S_kv=128, D=64)",
        kernel_factory=get_flash_attn_gqa_nki_kernel,
        build_inputs=_make_flash_attn_gqa_inputs,
    ),
    RealKernelCompileSpec(
        kernel_id="linear_ssm_decode_deltanet",
        kernel_source="nki_box.kernels.ssm.linear_ssm_decode:_linear_ssm_decode_kernel",
        description="Real @nki.jit single-step Gated DeltaNet decode (D_k=128, D_v=128)",
        kernel_factory=get_linear_ssm_decode_nki_kernel,
        build_inputs=_make_linear_ssm_decode_inputs,
    ),
)

ALLOCATOR_MODE_BY_NAME: dict[str, AllocatorMode] = {
    "linear": AllocatorMode.LINEAR,
    "coloring": AllocatorMode.COLORING,
}


def detect_compiler_version(compiler_bin: str) -> str:
    proc = subprocess.run(
        [compiler_bin, "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    output = (proc.stdout or proc.stderr).strip()
    return output.splitlines()[0] if output else "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scale_bytes(value: float, unit: str) -> int:
    u = unit.lower()
    if u in ("b", "byte", "bytes"):
        return int(round(value))
    if u in ("kb", "kib"):
        return int(round(value * 1024))
    if u in ("mb", "mib"):
        return int(round(value * 1024 * 1024))
    if u in ("gb", "gib"):
        return int(round(value * 1024 * 1024 * 1024))
    return int(round(value))


def extract_sbuf_spill_from_logs(
    artifacts_dir: Path,
) -> tuple[int | None, str, str | None, list[str]]:
    """Inspect real `neuronx-cc` log files in `artifacts_dir` for SBUF spill byte reports.

    Parses explicit `neuronx-cc` `[OOMChecker]` (`including <N><unit> anticipated spills from SB`)
    and `[BackendDriver]` (`Peak scratchpad usage: <N>`) lines, failing closed (`None`) if no
    explicit numeric compiler memory/spill report is present.
    """
    candidates = [
        artifacts_dir / "log-neuron-cc.txt",
        *sorted(artifacts_dir.rglob("log-neuron-cc*.txt")),
        *sorted(artifacts_dir.rglob("*neuron*cc*.log")),
    ]
    seen: set[Path] = set()
    log_files: list[Path] = []
    for p in candidates:
        if p.is_file() and p not in seen:
            seen.add(p)
            log_files.append(p)

    if not log_files:
        return None, "missing log-neuron-cc.txt in artifacts_dir", None, []

    primary_log = log_files[0]
    combined = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in log_files)
    matched_lines = [
        line.strip()
        for line in combined.splitlines()
        if re.search(r"anticipated spills from SB|Peak scratchpad usage:", line, re.IGNORECASE)
    ]

    # Exact neuronx-cc 2.x patterns:
    #   [OOMChecker]: HBM peak internal usage: 0B (including 0B anticipated spills from SB)
    #   [BackendDriver]: Peak scratchpad usage: 0
    unit_patterns = (
        re.compile(
            r"including\s+(\d+(?:\.\d+)?)\s*(B|KB|KiB|MB|MiB|GB|GiB)\s+anticipated\s+spills\s+from\s+SB",
            re.IGNORECASE,
        ),
        re.compile(
            r"sbuf[_\s]+spill(?:ed)?[_\s]*bytes?\s*[:=]\s*(\d+(?:\.\d+)?)\s*(B|bytes?|KB|KiB|MB|MiB|GB|GiB)?\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"total\s+(?:sbuf\s+)?spill\s+size\s*[:=]\s*(\d+(?:\.\d+)?)\s*(B|bytes?|KB|KiB|MB|MiB|GB|GiB)\b",
            re.IGNORECASE,
        ),
    )
    scratchpad_pattern = re.compile(r"Peak\s+scratchpad\s+usage:\s*(\d+)\b", re.IGNORECASE)

    max_spill_bytes = 0
    oom_matches = 0
    for pat in unit_patterns:
        for m in pat.finditer(combined):
            val = float(m.group(1))
            unit = m.group(2) or "B"
            max_spill_bytes = max(max_spill_bytes, _scale_bytes(val, unit))
            oom_matches += 1

    scratchpad_matches = 0
    max_scratchpad_bytes = 0
    for m in scratchpad_pattern.finditer(combined):
        max_scratchpad_bytes = max(max_scratchpad_bytes, int(m.group(1)))
        scratchpad_matches += 1

    if oom_matches > 0 or scratchpad_matches > 0:
        reported_bytes = max(max_spill_bytes, max_scratchpad_bytes)
        return (
            reported_bytes,
            (
                f"parsed {reported_bytes} B from {primary_log.name} "
                f"(OOMChecker SB spills={max_spill_bytes} B [{oom_matches} hits], "
                f"BackendDriver peak scratchpad={max_scratchpad_bytes} B [{scratchpad_matches} hits])"
            ),
            str(primary_log),
            matched_lines[:20],
        )

    return (
        None,
        f"no [OOMChecker] SB spill or [BackendDriver] scratchpad line found in {primary_log.name}",
        str(primary_log),
        matched_lines[:20],
    )


def compile_real_nki_kernel(
    spec: RealKernelCompileSpec,
    allocator_name: str,
    output_dir: Path,
    target: str,
    lnc: int,
) -> dict[str, Any]:
    """Compile one real `@nki.jit` kernel through NKI MLIR verifier -> BIR -> `neuronx-cc` `.neff`."""
    allocator_mode = ALLOCATOR_MODE_BY_NAME[allocator_name]
    kernel_dir = (output_dir / f"{spec.kernel_id}_{target}_lnc{lnc}_{allocator_name}").resolve()
    if kernel_dir.exists():
        shutil.rmtree(kernel_dir)
    kernel_dir.mkdir(parents=True, exist_ok=True)

    neff_path = (output_dir / f"{spec.kernel_id}_{target}_lnc{lnc}_{allocator_name}.neff").resolve()
    summary_log_path = (
        output_dir / f"{spec.kernel_id}_{target}_lnc{lnc}_{allocator_name}.compile.log"
    ).resolve()

    # Never allow NKI_SIMULATOR to hijack compilation
    os.environ.pop("NKI_SIMULATOR", None)
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = target
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)

    compiled_mod = importlib.import_module("nki.framework.compiled")
    kernel_mod = importlib.import_module("nki.framework.kernel")
    ncc_mod = importlib.import_module("nki.compiler.ncc_driver")

    standalone_cls = compiled_mod.StandaloneKernel
    compile_kernel_to_nir = compiled_mod.compile_kernel_to_nir
    set_active_top_level_kernel = kernel_mod._set_active_top_level_kernel
    compile_bir_to_neff = ncc_mod.compile_bir_to_neff
    effective_pipeline_options = ncc_mod.effective_pipeline_options

    t0 = time.monotonic()
    kernel_obj = spec.kernel_factory(allocator_mode)
    if kernel_obj is None:
        return {
            "kernel_id": spec.kernel_id,
            "kernel_source": spec.kernel_source,
            "allocator": allocator_name,
            "target": target,
            "lnc": lnc,
            "status": "failed",
            "compile_seconds": round(time.monotonic() - t0, 3),
            "error": "Kernel factory returned None (NKI SDK unavailable).",
        }

    args, kwargs = spec.build_inputs()
    try:
        standalone = kernel_obj._to_subclass(
            standalone_cls,
            target=target,
            artifacts_dir=str(kernel_dir),
        )
        frontend = standalone._frontend_cls(enable_backend_opt=standalone._enable_backend_opt)
        bound_inputs = standalone._bind_args(args, kwargs)
        compile_opts = replace(
            standalone._compile_opts(),
            target=target,
            lnc=lnc,
            artifacts_dir=str(kernel_dir),
            output_path=str(neff_path),
        )
        pipeline_opts = list(effective_pipeline_options(compile_opts))
        compile_mode = getattr(compile_opts, "compile_mode", None)

        with set_active_top_level_kernel(standalone):
            nir = compile_kernel_to_nir(
                standalone,
                inputs=bound_inputs,
                compile_opts=compile_opts,
                frontend=frontend,
                enable_cache=False,
            )
            compiled = compile_bir_to_neff(
                compile_opts,
                nir,
                input_arrays=[],
                argument_names=[s.name for s in nir.descriptor.input_specs],
                output_arg_names=[s.name for s in nir.descriptor.output_specs],
            )
    except Exception as exc:
        elapsed_sec = round(time.monotonic() - t0, 3)
        err_text = f"{type(exc).__name__}: {exc}"
        summary_log_path.write_text(
            f"[kernel_id] {spec.kernel_id}\n"
            f"[kernel_source] {spec.kernel_source}\n"
            f"[allocator] {allocator_name}\n"
            f"[status] FAILED\n"
            f"[error]\n{err_text}\n",
            encoding="utf-8",
        )
        return {
            "kernel_id": spec.kernel_id,
            "kernel_source": spec.kernel_source,
            "allocator": allocator_name,
            "target": target,
            "lnc": lnc,
            "status": "failed",
            "compile_seconds": elapsed_sec,
            "neff_path": str(neff_path),
            "log_path": str(summary_log_path),
            "error_tail": err_text[-1600:],
        }

    elapsed_sec = round(time.monotonic() - t0, 3)
    mlir_path = kernel_dir / "module.mlir"
    spill_bytes, spill_evidence, ncc_log_path, spill_lines = extract_sbuf_spill_from_logs(
        kernel_dir
    )
    bir_allocation = getattr(nir, "allocation", None)
    actual_neff = Path(getattr(compiled, "neff_path", str(neff_path)))

    summary_lines = [
        f"[kernel_id] {spec.kernel_id}",
        f"[kernel_source] {spec.kernel_source}",
        f"[description] {spec.description}",
        f"[target] {target} lnc={lnc} allocator={allocator_name}",
        f"[compile_mode] {compile_mode}",
        f"[bir_allocation] {bir_allocation}",
        f"[effective_pipeline_options] {pipeline_opts}",
        f"[mlir_path] {mlir_path} (exists={mlir_path.is_file()}, bytes={mlir_path.stat().st_size if mlir_path.is_file() else 0})",
        f"[neff_path] {actual_neff} (exists={actual_neff.is_file()}, bytes={actual_neff.stat().st_size if actual_neff.is_file() else 0})",
        f"[ncc_log_path] {ncc_log_path}",
        f"[sbuf_spill_bytes] {spill_bytes} ({spill_evidence})",
        f"[spill_log_lines] {spill_lines}",
        f"[timings_sec] total={elapsed_sec} frontend={round(getattr(compiled, 'frontend_time', 0.0), 3)} "
        f"mlir={round(getattr(compiled, 'mlir_time', 0.0), 3)} ncc={round(getattr(compiled, 'neuronx_cc_time', 0.0), 3)}",
    ]
    summary_log_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    if not actual_neff.is_file() or actual_neff.stat().st_size == 0:
        return {
            "kernel_id": spec.kernel_id,
            "kernel_source": spec.kernel_source,
            "allocator": allocator_name,
            "target": target,
            "lnc": lnc,
            "status": "failed",
            "compile_seconds": elapsed_sec,
            "neff_path": str(actual_neff),
            "log_path": str(summary_log_path),
            "error_tail": f"Expected compiled NEFF artifact missing or empty at {actual_neff}",
        }

    return {
        "kernel_id": spec.kernel_id,
        "kernel_source": spec.kernel_source,
        "description": spec.description,
        "allocator": allocator_name,
        "compile_mode": compile_mode,
        "bir_allocation_reported": bir_allocation,
        "effective_pipeline_options": pipeline_opts,
        "target": target,
        "lnc": lnc,
        "status": "compiled",
        "compile_seconds": elapsed_sec,
        "mlir_path": str(mlir_path),
        "mlir_bytes": mlir_path.stat().st_size if mlir_path.is_file() else 0,
        "neff_path": str(actual_neff),
        "neff_bytes": actual_neff.stat().st_size,
        "sha256": sha256_file(actual_neff),
        "ncc_log_path": ncc_log_path,
        "sbuf_spill_bytes": spill_bytes,
        "sbuf_spill_evidence": spill_evidence,
        "spill_log_lines": spill_lines,
        "log_path": str(summary_log_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile real @nki.jit kernels from src/nki_box/kernels/ to trn2 LNC=2 .neff."
    )
    parser.add_argument(
        "--allocators",
        default="linear,coloring",
        help="Comma-separated real CompileConfig allocators (linear,coloring).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("build/neff"),
        help="Directory to write compiled .neff files, MLIR dumps, logs, and manifest.json.",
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
    unknown_allocs = [a for a in allocators if a not in ALLOCATOR_MODE_BY_NAME]
    if unknown_allocs:
        print(
            f"[compile_trn2_microkernels] Unsupported allocators: {unknown_allocs}. "
            f"Valid: {sorted(ALLOCATOR_MODE_BY_NAME)}",
            file=sys.stderr,
        )
        return 2

    host_system = platform.system()
    host_machine = platform.machine()
    compiler_bin = shutil.which("neuronx-cc")
    has_nki = importlib.util.find_spec("nki") is not None
    has_neuronxcc = importlib.util.find_spec("neuronxcc") is not None

    if (
        host_system != "Linux"
        or host_machine not in ("x86_64", "AMD64")
        or not compiler_bin
        or not has_nki
        or not has_neuronxcc
    ):
        reason = (
            f"AWS Neuron NKI compiler unavailable on host={host_system}/{host_machine} "
            f"(neuronx-cc={compiler_bin or 'missing'}, "
            f"nki={'present' if has_nki else 'missing'}, "
            f"neuronxcc={'present' if has_neuronxcc else 'missing'}). "
            "Run on Linux x86_64 with requirements-neuron-linux-x86_64.txt installed."
        )
        print(f"[compile_trn2_microkernels] BLOCKED: {reason}", file=sys.stderr)
        return 0 if args.allow_skip_no_sdk else 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    compiler_version = detect_compiler_version(compiler_bin)
    nki_mod = importlib.import_module("nki")
    nki_version = str(getattr(nki_mod, "__version__", "unknown"))

    artifacts: list[dict[str, Any]] = []
    failures = 0

    for spec in REAL_KERNEL_SPECS:
        for alloc in allocators:
            record = compile_real_nki_kernel(spec, alloc, args.output_dir, args.target, args.lnc)
            artifacts.append(record)
            if record["status"] != "compiled":
                failures += 1
                print(
                    f"[compile_trn2_microkernels] FAILED {spec.kernel_id}[{alloc}]:\n"
                    f"{record.get('error_tail', record.get('error', 'unknown error'))}",
                    file=sys.stderr,
                )
            else:
                print(
                    f"[compile_trn2_microkernels] OK {spec.kernel_id}[{alloc}] "
                    f"mode={record['compile_mode']} bir_alloc={record['bir_allocation_reported']} "
                    f"neff={record['neff_bytes']}B spill={record['sbuf_spill_bytes']}B "
                    f"({record['sbuf_spill_evidence']})"
                )

    manifest = {
        "schema_version": "2.0",
        "compilation_pipeline": "nki_real_jit_to_mlir_bir_neff",
        "generated_utc": datetime.now(UTC).isoformat(),
        "host_platform": f"{host_system}-{host_machine}",
        "target": args.target,
        "lnc": args.lnc,
        "compiler_bin": compiler_bin,
        "compiler_version": compiler_version,
        "nki_version": nki_version,
        "allocators_requested": allocators,
        "total_artifacts": len(artifacts),
        "failed_artifacts": failures,
        "artifacts": artifacts,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[compile_trn2_microkernels] compiler='{compiler_version}' nki='{nki_version}' "
        f"compiled={len(artifacts) - failures}/{len(artifacts)} manifest={manifest_path}"
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
