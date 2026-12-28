# SPDX-License-Identifier: Apache-2.0
"""Golden oracle & NKI SDK simulation tests for Primitive #4 (Fused RMSNorm + FP8/MXFP8 Quant)."""

from __future__ import annotations

import numpy as np
import pytest

from nki_box.contracts.kernel import AllocatorMode, ExecBackend, FallbackReason
from nki_box.kernels.dispatch import is_nki_kernel_instance, is_nkilib_available
from nki_box.kernels.nkilib_adapter import probe_nkilib_inventory
from nki_box.kernels.norm_quant import (
    dispatch_rmsnorm_quant_nkilib,
    get_fused_rmsnorm_quant_nki_kernel,
    reference_fused_rmsnorm_quant,
    simulate_fused_rmsnorm_quant,
)


def test_fused_rmsnorm_quant_fp8_and_mxfp8_golden_oracle() -> None:
    """Verify fused RMSNorm + dynamic FP8 (`e4m3fn`) and block-32 MXFP8 quantization parity."""
    rng = np.random.default_rng(512)
    x = rng.normal(0.0, 2.0, size=(32, 256)).astype(np.float32)
    weight = rng.uniform(0.5, 1.5, size=(256,)).astype(np.float32)

    # Independent unfused RMSNorm reference
    x64 = x.astype(np.float64)
    expected_norm = (x64 / np.sqrt(np.mean(x64**2, axis=-1, keepdims=True) + 1e-6) * weight).astype(
        np.float32
    )

    out_fp8 = reference_fused_rmsnorm_quant(x, weight, eps=1e-6, mode="fp8_e4m3")
    assert out_fp8.quantized_u8.shape == (32, 256)
    assert out_fp8.scales.shape == (32,)
    np.testing.assert_allclose(out_fp8.normalized_fp32, expected_norm, rtol=1e-6, atol=1e-6)
    rel_err_fp8 = float(
        np.linalg.norm(out_fp8.dequantized_fp32 - expected_norm) / np.linalg.norm(expected_norm)
    )
    assert rel_err_fp8 < 0.04

    out_mxfp8 = reference_fused_rmsnorm_quant(x, weight, eps=1e-6, mode="mxfp8", block_size=32)
    assert out_mxfp8.quantized_u8.shape == (32, 256)
    assert out_mxfp8.scales.shape == (32, 8)
    assert out_mxfp8.scales.dtype == np.uint8
    rel_err_mxfp8 = float(
        np.linalg.norm(out_mxfp8.dequantized_fp32 - expected_norm) / np.linalg.norm(expected_norm)
    )
    assert rel_err_mxfp8 < 0.04


def test_nkilib_adapter_inventory_and_fallback_reporting() -> None:
    """Verify Apache-2.0 `nkilib` adapter cleanly reports presence or explicit fallback reason."""
    inv = probe_nkilib_inventory()
    expected_names = {
        "rmsnorm_quant",
        "quantization",
        "attention_cte",
        "attention_tkg",
        "bwmm_shard_on_block",
    }
    assert set(inv.kernels.keys()) == expected_names

    fn, probe = dispatch_rmsnorm_quant_nkilib()
    if not is_nkilib_available():
        assert fn is None
        assert probe.available is False
        assert probe.backend == ExecBackend.FALLBACK_TORCH_NEURON
        assert probe.fallback_reason == FallbackReason.NKI_SDK_NOT_INSTALLED
    else:
        assert probe.name == "rmsnorm_quant"


@pytest.mark.nki_sdk
def test_nki_simulate_fused_rmsnorm_quant(require_nki_sim: None) -> None:
    """Real `nki.simulate` test for fused RMSNorm + FP8 quantization (scales & dequantized output)."""
    del require_nki_sim
    assert is_nki_kernel_instance(get_fused_rmsnorm_quant_nki_kernel(AllocatorMode.COLORING))

    rng = np.random.default_rng(909)
    x = rng.normal(0.0, 1.5, size=(128, 256)).astype(np.float32)
    weight = rng.uniform(0.8, 1.2, size=(256,)).astype(np.float32)

    sim_q, sim_scales = simulate_fused_rmsnorm_quant(x, weight, eps=1e-6)
    ref = reference_fused_rmsnorm_quant(x, weight, eps=1e-6, mode="fp8_e4m3")
    np.testing.assert_allclose(sim_scales, ref.scales, rtol=2e-2, atol=1e-3)
    sim_deq = sim_q * sim_scales[:, None]
    rel_err = float(
        np.linalg.norm(sim_deq - ref.normalized_fp32) / np.linalg.norm(ref.normalized_fp32)
    )
    assert rel_err < 0.05
