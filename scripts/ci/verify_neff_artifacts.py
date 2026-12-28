#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify compiled trn2 real `@nki.jit` .neff manifest integrity, MLIR dumps, CompileConfig, and SBUF spill."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

# Supported NEFF binary/archive signatures:
# - NEFF v2 native container (neuronx-cc 2.x trn2/trn3): little-endian uint64 format version 2
# - Legacy/compressed archive wrappers: NEFF, ELF, ZIP, GZIP, ZSTD, or POSIX tar
VALID_NEFF_MAGICS = (
    b"\x02\x00\x00\x00\x00\x00\x00\x00",
    b"\x7fELF",
    b"NEFF",
    b"PK\x03\x04",
    b"\x1f\x8b",
    b"\x28\xb5\x2f\xfd",
)

REQUIRED_KERNEL_MODULES: frozenset[str] = frozenset(
    {
        "nki_box.kernels.mxfp4.trn2_fused_moe_gemm",
        "nki_box.kernels.norm_quant.fused_rmsnorm_quant",
        "nki_box.kernels.attn.flash_attn_gqa_split_kv",
        "nki_box.kernels.ssm.linear_ssm_decode",
    }
)

EXPECTED_COMPILE_MODE: dict[str, str] = {
    "linear": "enable-alloc=linear",
    "coloring": "enable-alloc=legacy",
}


def is_valid_neff_binary(neff_path: Path) -> bool:
    header = neff_path.read_bytes()[:8]
    if any(header.startswith(magic) for magic in VALID_NEFF_MAGICS):
        return True
    try:
        return tarfile.is_tarfile(neff_path)
    except OSError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(
    manifest_path: Path,
    max_sbuf_spill_bytes: int,
    required_allocators: set[str],
) -> tuple[int, list[str]]:
    if not manifest_path.is_file():
        return 0, [f"Manifest file not found: {manifest_path}"]

    try:
        raw: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return 0, [f"Invalid JSON in manifest {manifest_path}: {exc}"]

    if raw.get("compilation_pipeline") != "nki_real_jit_to_mlir_bir_neff":
        return 0, [
            f"Manifest compilation_pipeline must be 'nki_real_jit_to_mlir_bir_neff', "
            f"got {raw.get('compilation_pipeline')!r}"
        ]

    artifacts = raw.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return 0, ["Manifest contains zero compiled artifacts."]

    errors: list[str] = []
    seen_allocators: set[str] = set()
    seen_modules: set[str] = set()

    for idx, entry in enumerate(artifacts):
        if not isinstance(entry, dict):
            errors.append(f"Artifact #{idx} is not an object.")
            continue

        kernel_id = str(entry.get("kernel_id", f"idx_{idx}"))
        kernel_source = str(entry.get("kernel_source", ""))
        allocator = str(entry.get("allocator", "unknown"))
        status = str(entry.get("status", "unknown"))
        if status != "compiled":
            errors.append(f"{kernel_id}[{allocator}]: compile status is '{status}'")
            continue

        if not kernel_source.startswith("nki_box.kernels."):
            errors.append(
                f"{kernel_id}[{allocator}]: kernel_source '{kernel_source}' is not a real "
                "src/nki_box/kernels/ module"
            )
        else:
            seen_modules.add(kernel_source.split(":", 1)[0])

        seen_allocators.add(allocator)

        # Verify CompileConfig allocator option genuinely propagated into NKI compile_mode
        expected_mode = EXPECTED_COMPILE_MODE.get(allocator)
        actual_mode = entry.get("compile_mode")
        if expected_mode is not None and actual_mode != expected_mode:
            errors.append(
                f"{kernel_id}[{allocator}]: expected CompileConfig mode '{expected_mode}', "
                f"got '{actual_mode}'"
            )

        # Verify real NKI MLIR dump was produced
        mlir_path = Path(str(entry.get("mlir_path", "")))
        if not mlir_path.is_file() or mlir_path.stat().st_size <= 0:
            errors.append(
                f"{kernel_id}[{allocator}]: missing or empty NKI MLIR dump at {mlir_path}"
            )

        neff_path = Path(str(entry.get("neff_path", "")))
        if not neff_path.is_file():
            errors.append(f"{kernel_id}[{allocator}]: missing .neff artifact at {neff_path}")
            continue

        actual_size = neff_path.stat().st_size
        if actual_size <= 0:
            errors.append(f"{kernel_id}[{allocator}]: empty 0-byte .neff artifact")
            continue

        if not is_valid_neff_binary(neff_path):
            header = neff_path.read_bytes()[:8]
            errors.append(
                f"{kernel_id}[{allocator}]: unrecognized .neff magic/archive header {header!r}"
            )

        expected_sha = str(entry.get("sha256", ""))
        actual_sha = sha256_file(neff_path)
        if not expected_sha or actual_sha != expected_sha:
            errors.append(
                f"{kernel_id}[{allocator}]: SHA-256 mismatch "
                f"(manifest={expected_sha[:12]}, actual={actual_sha[:12]})"
            )

        raw_spill = entry.get("sbuf_spill_bytes")
        if not isinstance(raw_spill, int) or isinstance(raw_spill, bool):
            errors.append(
                f"{kernel_id}[{allocator}]: sbuf_spill_bytes missing or unmeasured "
                f"(value={raw_spill!r}, evidence={entry.get('sbuf_spill_evidence')!r})"
            )
        elif raw_spill < 0 or raw_spill > max_sbuf_spill_bytes:
            errors.append(
                f"{kernel_id}[{allocator}]: SBUF spill {raw_spill} B exceeds "
                f"budget {max_sbuf_spill_bytes} B"
            )

    missing_allocators = required_allocators - seen_allocators
    if missing_allocators:
        errors.append(
            f"Missing compiled artifacts for required allocators: {sorted(missing_allocators)}"
        )

    missing_modules = REQUIRED_KERNEL_MODULES - seen_modules
    if missing_modules:
        errors.append(
            f"Missing compiled artifacts for required real NKI kernel modules: {sorted(missing_modules)}"
        )

    return len(artifacts), errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit compiled trn2 real NKI .neff manifest.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("build/neff/manifest.json"),
        help="Path to manifest.json emitted by compile_trn2_microkernels.py.",
    )
    parser.add_argument(
        "--max-sbuf-spill-bytes",
        type=int,
        default=0,
        help="Maximum permitted SBUF spill in bytes (default: 0).",
    )
    parser.add_argument(
        "--required-allocators",
        default="linear,coloring",
        help="Comma-separated allocators that must have passing artifacts.",
    )
    args = parser.parse_args(argv)

    req_allocs = {a.strip() for a in args.required_allocators.split(",") if a.strip()}
    count, errors = verify_manifest(args.manifest, args.max_sbuf_spill_bytes, req_allocs)

    print(
        f"[verify_neff_artifacts] manifest={args.manifest} "
        f"artifacts={count} violations={len(errors)}"
    )
    if errors:
        for err in errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
