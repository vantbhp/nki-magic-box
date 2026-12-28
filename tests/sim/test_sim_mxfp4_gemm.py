# SPDX-License-Identifier: Apache-2.0
"""Golden oracle parity & NKI SDK simulation tests for Primitive #1 (MXFP4 MoE GEMM & trn3 MX)."""

from __future__ import annotations

import numpy as np
import pytest

from nki_box.contracts.hardware import SiliconGen, load_hardware_profile
from nki_box.contracts.kernel import (
    AllocatorMode,
    DequantMode,
    ExecBackend,
    KernelPolicy,
    PrimitiveName,
)
from nki_box.kernels.dispatch import (
    build_compile_config,
    is_nki_sdk_available,
    select_kernel_backend,
)
from nki_box.kernels.mxfp4 import (
    dequantize_mxfp4,
    quantize_to_mxfp4,
    reference_mxfp4_moe_gemm,
    reference_mxfp4_swiglu_expert,
    reference_trn3_mx_matmul,
    simulate_trn2_mxfp4_gemm,
    supports_trn3_hw_mx,
)


def test_mxfp4_gemm_lut256_vs_scalar_alu_and_trn3_parity() -> None:
    """Verify bit-exact parity across LUT256_GATHER, SCALAR_ALU_U32, and trn3 HW MX oracles."""
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.5, size=(128, 256)).astype(np.float32)
    w_fp32 = rng.normal(0.0, 0.4, size=(256, 256)).astype(np.float32)
    w_mx = quantize_to_mxfp4(w_fp32, block_size=32, scale_axis=0, pack_layout="npair")

    y_lut_bf16 = reference_mxfp4_moe_gemm(
        x,
        w_mx.packed,
        w_mx.scales,
        compute_dtype="bf16",
        dequant_mode=DequantMode.LUT256_GATHER,
    )
    y_alu_bf16 = reference_mxfp4_moe_gemm(
        x,
        w_mx.packed,
        w_mx.scales,
        compute_dtype="bf16",
        dequant_mode=DequantMode.SCALAR_ALU_U32,
    )
    y_trn3 = reference_trn3_mx_matmul(x, w_mx.packed, w_mx.scales, compute_dtype="bf16")
    y_fp8 = reference_mxfp4_moe_gemm(
        x,
        w_mx.packed,
        w_mx.scales,
        compute_dtype="fp8",
        dequant_mode=DequantMode.LUT256_GATHER,
    )

    assert np.array_equal(y_lut_bf16, y_alu_bf16)
    assert np.array_equal(y_lut_bf16, y_trn3)
    # FP8 compute tracks BF16 reference closely in relative L2 error
    rel_err = float(np.linalg.norm(y_fp8 - y_lut_bf16) / np.linalg.norm(y_lut_bf16))
    assert rel_err < 0.05


def test_mxfp4_fused_swiglu_expert_oracle_matches_unfused() -> None:
    """Verify fused MXFP4 SwiGLU expert matches explicit dequantized FP32 SwiGLU reference."""
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 0.3, size=(32, 128)).astype(np.float32)
    w_gate = quantize_to_mxfp4(rng.normal(0.0, 0.3, size=(128, 256)).astype(np.float32))
    w_up = quantize_to_mxfp4(rng.normal(0.0, 0.3, size=(128, 256)).astype(np.float32))
    w_down = quantize_to_mxfp4(rng.normal(0.0, 0.3, size=(256, 128)).astype(np.float32))

    y_fused = reference_mxfp4_swiglu_expert(
        x,
        w_gate.packed,
        w_gate.scales,
        w_up.packed,
        w_up.scales,
        w_down.packed,
        w_down.scales,
        compute_dtype="fp32",
    )

    wg = np.asarray(dequantize_mxfp4(w_gate.packed, w_gate.scales), dtype=np.float64)
    wu = np.asarray(dequantize_mxfp4(w_up.packed, w_up.scales), dtype=np.float64)
    wd = np.asarray(dequantize_mxfp4(w_down.packed, w_down.scales), dtype=np.float64)
    g = x.astype(np.float64) @ wg
    u = x.astype(np.float64) @ wu
    expected = (((g / (1.0 + np.exp(-g))) * u) @ wd).astype(np.float32)
    np.testing.assert_allclose(y_fused, expected, rtol=1e-5, atol=1e-5)


def test_trn2_vs_trn3_backend_dispatch_and_compile_config() -> None:
    """Verify trn2 selects NKI_TRN2_CUSTOM and trn3 selects NKI_TRN3_HW_MX with CompileConfig."""
    trn2_caps = load_hardware_profile("trn2_48xlarge").capabilities()
    trn3_caps = load_hardware_profile("trn3_profile").capabilities()

    assert supports_trn3_hw_mx(trn2_caps) is False
    assert supports_trn3_hw_mx(trn3_caps) is True

    rec_trn2 = select_kernel_backend(
        op_name="moe_gate_up",
        primitive=PrimitiveName.MXFP4_GEMM_MOE,
        capabilities=trn2_caps,
        policy=KernelPolicy.NKI_FIRST,
        allocator_mode=AllocatorMode.COLORING,
        nki_sdk_override=True,
    )
    rec_trn3 = select_kernel_backend(
        op_name="moe_gate_up",
        primitive=PrimitiveName.MXFP4_GEMM_MOE,
        capabilities=trn3_caps,
        policy=KernelPolicy.NKI_FIRST,
        allocator_mode=AllocatorMode.LINEAR,
        nki_sdk_override=True,
    )
    assert rec_trn2.actual_backend == ExecBackend.NKI_TRN2_CUSTOM
    assert rec_trn3.actual_backend == ExecBackend.NKI_TRN3_HW_MX

    cfg = build_compile_config(AllocatorMode.COLORING, target=SiliconGen.TRN2)
    assert cfg is not None


@pytest.mark.nki_sdk
@pytest.mark.skipif(not is_nki_sdk_available(), reason="Requires AWS Neuron NKI SDK (Linux x86_64)")
def test_nki_simulate_trn2_mxfp4_gemm() -> None:
    """Real `nki.simulate` test for Trainium2 fused MXFP4 GEMM (runs on Linux x86_64 CI)."""
    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 0.25, size=(128, 128)).astype(np.float32)
    w_mx = quantize_to_mxfp4(rng.normal(0.0, 0.25, size=(128, 256)).astype(np.float32))

    sim_out = simulate_trn2_mxfp4_gemm(
        x,
        w_mx.packed,
        w_mx.scales,
        compute_dtype="bf16",
        dequant_mode=DequantMode.LUT256_GATHER,
        allocator_mode=AllocatorMode.COLORING,
    )
    ref_out = reference_mxfp4_moe_gemm(x, w_mx.packed, w_mx.scales, compute_dtype="bf16")
    np.testing.assert_allclose(sim_out, ref_out, rtol=2e-2, atol=2e-2)
