# SPDX-License-Identifier: Apache-2.0
"""Gate 2 physical AWS trn2.48xlarge silicon parity verification suite.

Clearly separates:
  1. Pure CPU reference math sanity checks (always runnable offline, explicitly labeled CPU-only).
  2. Physical silicon tests marked `@pytest.mark.silicon` and `@pytest.mark.gate2_trn2` that
     invoke real `@nki.jit` kernels on physical Trainium2 Neuron devices (skipped on non-trn2 hosts).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nki_box.contracts.kernel import AllocatorMode
from nki_box.kernels.attn import (
    get_flash_attn_gqa_nki_kernel,
    reference_flash_attn_gqa_split_kv,
)
from nki_box.kernels.dispatch import is_nki_kernel_instance, is_nki_sdk_available
from nki_box.kernels.mxfp4 import (
    build_lut256_tables,
    dequantize_mxfp4,
    get_trn2_mxfp4_nki_kernel,
    quantize_to_mxfp4,
    reference_mxfp4_moe_gemm,
)
from nki_box.kernels.mxfp4.trn2_fused_moe_gemm import SBUF_PARTITIONS
from nki_box.kernels.norm_quant import (
    TRN2_FP8_E4M3_MAX,
    get_fused_rmsnorm_quant_nki_kernel,
    reference_fused_rmsnorm_quant,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NEURON_SYS_DIR = Path("/sys/devices/virtual/neuron_device")


def _detect_trn2_chip_count() -> int:
    if not NEURON_SYS_DIR.is_dir():
        return 0
    return len([p for p in NEURON_SYS_DIR.iterdir() if p.name.startswith("neuron")])


def _has_trn2_silicon() -> bool:
    if os.environ.get("NKI_FORCE_GATE2_SILICON") == "1":
        return True
    return _detect_trn2_chip_count() >= 16


def _has_trn2_silicon_and_nki() -> bool:
    return _has_trn2_silicon() and is_nki_sdk_available()


SKIP_NO_TRN2 = pytest.mark.skipif(
    not _has_trn2_silicon(),
    reason="Requires physical AWS trn2.48xlarge host with 16 Neuron devices under /sys/devices/virtual/neuron_device.",
)

SKIP_NO_TRN2_NKI = pytest.mark.skipif(
    not _has_trn2_silicon_and_nki(),
    reason="Requires physical AWS trn2.48xlarge silicon and installed AWS Neuron NKI SDK (`nki`).",
)


# --- Pure CPU Reference Sanity Tests (explicitly NOT silicon execution) ---


def test_cpu_reference_mxfp4_and_trn2_fp8_240_bounds() -> None:
    """CPU-only golden reference sanity check for OCP MXFP4 and Trainium2 FP8 240.0 scaling bounds."""
    rng = np.random.default_rng(42)
    w_f32 = rng.normal(0.0, 0.5, size=(128, 64)).astype(np.float32)
    mx = quantize_to_mxfp4(w_f32, block_size=32, scale_axis=0, pack_layout="npair")
    deq = dequantize_mxfp4(mx.packed, mx.scales, block_size=32, scale_axis=0, pack_layout="npair")
    assert deq.shape == (128, 64)
    assert np.all(np.isfinite(deq))

    x = rng.normal(0.0, 2.0, size=(32, 128)).astype(np.float32)
    gain = rng.uniform(0.75, 1.25, size=(128,)).astype(np.float32)
    norm_out = reference_fused_rmsnorm_quant(x, gain, eps=1e-6, mode="fp8_e4m3")
    expected_scales = np.maximum(
        np.max(np.abs(norm_out.normalized_fp32), axis=-1) / TRN2_FP8_E4M3_MAX,
        1e-12,
    )
    np.testing.assert_allclose(norm_out.scales, expected_scales, rtol=1e-5, atol=1e-6)
    assert np.max(np.abs(norm_out.normalized_fp32 / norm_out.scales[:, None])) <= TRN2_FP8_E4M3_MAX + 1e-3


def test_gate2_deterministic_prompt_suite_integrity() -> None:
    """Verify Gate 2 deterministic evaluation suite has 16 valid prompts ready for serving bench."""
    suite_path = REPO_ROOT / "benchmarks/suites/gate2_deterministic_prompts.jsonl"
    assert suite_path.is_file()
    lines = [ln for ln in suite_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 16
    categories = {json.loads(ln)["category"] for ln in lines}
    assert categories == {"coding", "reasoning", "vietnamese", "tool_use"}


# --- Physical Trainium2 Silicon Parity Tests (Real @nki.jit Device Execution) ---


@pytest.mark.silicon
@pytest.mark.gate2_trn2
@SKIP_NO_TRN2
def test_trn2_hardware_topology_16_chips_64_lncs() -> None:
    """Verify physical trn2.48xlarge exposes 16 chips and LNC=2 runtime configuration."""
    chip_count = _detect_trn2_chip_count()
    assert chip_count == 16, f"Expected 16 Trainium2 physical chips, detected {chip_count}"
    lnc_env = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2")
    assert lnc_env == "2", f"Gate 2 requires NEURON_LOGICAL_NC_CONFIG=2, got {lnc_env!r}"

    proc = subprocess.run(
        ["neuron-ls", "--json-output"],
        check=True,
        capture_output=True,
        text=True,
    )
    devices = json.loads(proc.stdout)
    assert len(devices) == 16


@pytest.mark.silicon
@pytest.mark.gate2_trn2
@SKIP_NO_TRN2_NKI
def test_silicon_trn2_mxfp4_gemm_nki_jit_parity() -> None:
    """Execute real `@nki.jit` MXFP4 GEMM on physical Trainium2 silicon vs NumPy golden oracle."""
    assert not os.environ.get("NKI_SIMULATOR"), "Disable NKI_SIMULATOR for physical silicon parity."
    kernel: Any = get_trn2_mxfp4_nki_kernel(AllocatorMode.COLORING)
    assert is_nki_kernel_instance(kernel)

    rng = np.random.default_rng(2026)
    m_dim, k_dim, n_dim = 64, 128, 256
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

    device_out = np.asarray(
        kernel(
            x_t_f32,
            w_packed_u32,
            scale_lo,
            scale_hi,
            lut_lo_rep,
            lut_hi_rep,
            lut_e8m0_rep,
            use_fp8_double_row=False,
            use_scalar_alu_dequant=False,
        ),
        dtype=np.float32,
    )
    golden = reference_mxfp4_moe_gemm(x, w_mx.packed, w_mx.scales, compute_dtype="bf16")
    assert device_out.shape == golden.shape
    assert np.all(np.isfinite(device_out))
    np.testing.assert_allclose(device_out, golden, rtol=1e-2, atol=2e-2)


@pytest.mark.silicon
@pytest.mark.gate2_trn2
@SKIP_NO_TRN2_NKI
def test_silicon_fused_rmsnorm_quant_and_flash_attn_nki_jit_parity() -> None:
    """Execute real `@nki.jit` RMSNorm+FP8 (240.0 clamp) and tiled GQA FlashAttn on physical trn2."""
    assert not os.environ.get("NKI_SIMULATOR"), "Disable NKI_SIMULATOR for physical silicon parity."
    rms_kernel: Any = get_fused_rmsnorm_quant_nki_kernel(AllocatorMode.COLORING)
    attn_kernel: Any = get_flash_attn_gqa_nki_kernel(AllocatorMode.COLORING)
    assert is_nki_kernel_instance(rms_kernel)
    assert is_nki_kernel_instance(attn_kernel)

    rng = np.random.default_rng(777)
    x = np.ascontiguousarray(rng.normal(0.0, 1.5, size=(128, 256)).astype(np.float32))
    w = rng.uniform(0.8, 1.2, size=(256,)).astype(np.float32)
    w_rep = np.broadcast_to(w[None, :], (128, 256)).copy()

    q_dev, s_dev = rms_kernel(x, w_rep, 1e-6)
    q_arr = np.asarray(q_dev, dtype=np.float32)
    s_arr = np.asarray(s_dev, dtype=np.float32).squeeze(-1)
    assert np.all(np.isfinite(q_arr))
    assert float(np.max(np.abs(q_arr))) <= TRN2_FP8_E4M3_MAX + 1e-3

    rms_ref = reference_fused_rmsnorm_quant(x, w, eps=1e-6, mode="fp8_e4m3")
    np.testing.assert_allclose(s_arr, rms_ref.scales, rtol=2e-2, atol=1e-3)

    q_t = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(4, 64, 64)).astype(np.float32))
    k_t = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(2, 64, 128)).astype(np.float32))
    v = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(2, 128, 64)).astype(np.float32))
    scale = float(1.0 / np.sqrt(64.0))
    attn_dev = np.asarray(attn_kernel(q_t, k_t, v, scale, causal=True, kv_block_size=64), dtype=np.float32)
    attn_ref = reference_flash_attn_gqa_split_kv(
        np.transpose(q_t, (0, 2, 1))[None, ...],
        np.transpose(k_t, (0, 2, 1))[None, ...],
        v[None, ...],
        causal=True,
        num_kv_splits=1,
    )[0]
    assert np.all(np.isfinite(attn_dev))
    np.testing.assert_allclose(attn_dev, attn_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.silicon
@pytest.mark.gate2_trn2
@SKIP_NO_TRN2
def test_gate2_neff_manifest_zero_sbuf_spill() -> None:
    """Verify Gate 2 compiled .neff manifest exists and meets SBUF Spill == 0 B."""
    manifest = Path(os.environ.get("NKI_GATE2_MANIFEST", REPO_ROOT / "build/neff/manifest.json"))
    assert manifest.is_file(), f"Compiled Gate 2 manifest missing: {manifest}"

    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data.get("failed_artifacts") == 0
    for entry in data.get("artifacts", []):
        assert entry.get("sbuf_spill_bytes") == 0, (
            f"SBUF spill violation in {entry.get('kernel_id')}: {entry.get('sbuf_spill_bytes')} B"
        )
