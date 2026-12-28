# SPDX-License-Identifier: Apache-2.0
"""Primitive #4: Fused RMSNorm + Dynamic FP8 (e4m3fn) / Block-32 MXFP8 Quantization inside SBUF."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from nki_box.kernels.attn.flash_attn_gqa_split_kv import (
    FP8_E4M3FN_LUT,
    FP8_E4M3FN_MAX,
    dequantize_fp8_e4m3fn,
    quantize_fp8_e4m3fn,
)
from nki_box.kernels.dispatch import is_nki_sdk_available
from nki_box.kernels.mxfp4.format_ocp import (
    E8M0_EXPONENT_BIAS,
    E8M0_NAN_CODE,
    OCP_MXFP4_BLOCK_SIZE,
    build_lut256_tables,
)
from nki_box.kernels.nkilib_adapter import NkilibProbeResult, resolve_nkilib_callable

MXFP8_EMAX = 8  # Largest power-of-two in FP8 E4M3FN is 2^8 = 256.0 (max finite = 448.0).


@dataclass(frozen=True, slots=True)
class FusedRmsNormQuantOutput:
    """Output bundle from fused RMSNorm + quantization."""

    quantized_u8: NDArray[np.uint8]
    scales: NDArray[np.float32] | NDArray[np.uint8]
    normalized_fp32: NDArray[np.float32]
    dequantized_fp32: NDArray[np.float32]
    mode: Literal["fp8_e4m3", "mxfp8"]


def reference_fused_rmsnorm_quant(
    x: NDArray[np.floating[Any]],
    weight: NDArray[np.floating[Any]],
    *,
    eps: float = 1e-6,
    mode: Literal["fp8_e4m3", "mxfp8"] = "fp8_e4m3",
    block_size: int = OCP_MXFP4_BLOCK_SIZE,
) -> FusedRmsNormQuantOutput:
    """Exact NumPy golden oracle for fused RMSNorm + dynamic FP8 (`e4m3fn`) or block-32 MXFP8.

    Args:
        x: Activation tensor `[..., H]`.
        weight: RMSNorm gain vector `[H]`.
        eps: Variance epsilon for numerical stability.
        mode: `"fp8_e4m3"` (per-row FP32 scale) or `"mxfp8"` (block-32 E8M0 shared scales).
        block_size: Block length along last axis for `"mxfp8"` (default 32).
    """
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    if x64.ndim < 1 or w64.ndim != 1 or x64.shape[-1] != w64.shape[0]:
        raise ValueError(f"Expected x[..., H] and weight[H], got x={x64.shape}, w={w64.shape}")

    rms_inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    norm_f64 = x64 * rms_inv * w64
    norm_f32 = norm_f64.astype(np.float32)

    if mode == "fp8_e4m3":
        fp8_res = quantize_fp8_e4m3fn(norm_f64, scale_axis=(-1,))
        deq_f32 = dequantize_fp8_e4m3fn(fp8_res)
        return FusedRmsNormQuantOutput(
            quantized_u8=fp8_res.data_u8,
            scales=fp8_res.scales.squeeze(-1),
            normalized_fp32=norm_f32,
            dequantized_fp32=deq_f32,
            mode="fp8_e4m3",
        )

    hidden = norm_f64.shape[-1]
    if hidden % block_size != 0:
        raise ValueError(
            f"Hidden dimension {hidden} must be divisible by block_size={block_size} for mxfp8."
        )
    leading_shape = norm_f64.shape[:-1]
    num_blocks = hidden // block_size
    blocks = norm_f64.reshape(*leading_shape, num_blocks, block_size)

    has_nan = np.any(~np.isfinite(blocks), axis=-1)
    safe_abs = np.where(np.isfinite(blocks), np.abs(blocks), 0.0)
    amax = np.max(safe_abs, axis=-1)

    scale_u8 = np.zeros(amax.shape, dtype=np.uint8)
    nonzero = (amax > 0.0) & (~has_nan)
    if np.any(nonzero):
        shared_exp = np.floor(np.log2(amax[nonzero])).astype(np.int32) - MXFP8_EMAX
        scale_u8[nonzero] = np.clip(shared_exp + E8M0_EXPONENT_BIAS, 0, 254).astype(np.uint8)
    scale_u8 = np.where(has_nan, np.uint8(E8M0_NAN_CODE), scale_u8)

    tables = build_lut256_tables()
    scale_f64 = tables.lut_e8m0_fp64[scale_u8]
    scaled_blocks = np.where(
        np.isnan(scale_f64[..., None]),
        np.nan,
        blocks / scale_f64[..., None],
    )
    # Quantize each pre-scaled block element directly into FP8 E4M3FN with unit scale
    q_blocks = _encode_fp8_e4m3fn_unscaled(scaled_blocks).reshape(*leading_shape, hidden)
    decoded_m = FP8_E4M3FN_LUT[q_blocks].astype(np.float64)
    expanded_scales = np.repeat(scale_f64, block_size, axis=-1)
    deq_f32 = (decoded_m * expanded_scales).astype(np.float32)

    return FusedRmsNormQuantOutput(
        quantized_u8=q_blocks,
        scales=scale_u8,
        normalized_fp32=norm_f32,
        dequantized_fp32=deq_f32,
        mode="mxfp8",
    )


def _encode_fp8_e4m3fn_unscaled(values: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Encode already-scaled float64 values directly into OCP FP8 E4M3FN uint8 bytes."""
    sign_bit = np.signbit(values).astype(np.uint8) << np.uint8(7)
    mag = np.minimum(np.abs(values), FP8_E4M3FN_MAX)
    codes = np.zeros(values.shape, dtype=np.uint8)
    is_nan = np.isnan(values)

    sub_mask = (~is_nan) & (mag < 2.0**-6)
    if np.any(sub_mask):
        q_sub = np.rint(mag[sub_mask] * (2.0**9)).astype(np.int32)
        codes[sub_mask] = np.where(q_sub >= 8, np.uint8(1 << 3), q_sub.astype(np.uint8))

    norm_mask = (~is_nan) & (~sub_mask) & (mag > 0.0)
    if np.any(norm_mask):
        vals = mag[norm_mask]
        exp_unbiased = np.clip(np.floor(np.log2(vals)).astype(np.int32), -6, 8)
        frac = vals / np.ldexp(np.ones_like(vals), exp_unbiased) - 1.0
        mant = np.rint(frac * 8.0).astype(np.int32)
        carry = mant >= 8
        exp_unbiased = exp_unbiased + carry.astype(np.int32)
        mant = np.where(carry, 0, mant)
        exp_biased = np.clip(exp_unbiased + 7, 1, 15)
        overflow = (exp_biased == 15) & (mant >= 7)
        mant = np.where(overflow, 6, mant)
        codes[norm_mask] = ((exp_biased << 3) | mant).astype(np.uint8)

    return np.where(is_nan, np.uint8(0x7F), (sign_bit | codes).astype(np.uint8))


def dispatch_rmsnorm_quant_nkilib() -> tuple[Any | None, NkilibProbeResult]:
    """Probe official `nkilib.core.rmsnorm_quant` with transparent fallback metadata."""
    return resolve_nkilib_callable("rmsnorm_quant")


def _define_fused_rmsnorm_quant_nki_kernel() -> Any:
    """Construct the real `@nki.jit` fused RMSNorm + FP8 quantization kernel in SBUF."""
    if not is_nki_sdk_available():
        return None

    nki = importlib.import_module("nki")
    nisa = importlib.import_module("nki.isa")
    nl = importlib.import_module("nki.language")

    def _fused_rmsnorm_quant_kernel(
        x_hbm: Any,
        weight_hbm: Any,
        eps: float = 1e-6,
    ) -> tuple[Any, Any]:
        """Fused RMSNorm + per-row dynamic FP8 quantization completely inside SBUF."""
        num_rows, hidden = x_hbm.shape
        p_max = nl.tile_size.pmax
        num_tiles = (num_rows + p_max - 1) // p_max

        q_out_hbm = nl.ndarray((num_rows, hidden), dtype=nl.float8_e4m3, buffer=nl.shared_hbm)
        scale_out_hbm = nl.ndarray((num_rows, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        w_sb = nl.ndarray((1, hidden), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=w_sb, src=weight_hbm, oob_mode=nisa.oob_mode.skip)

        for tile_idx in nl.affine_range(num_tiles):
            row_off = tile_idx * p_max
            x_sb = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=x_sb,
                src=x_hbm[row_off : row_off + p_max, :],
                oob_mode=nisa.oob_mode.skip,
            )

            sq_mean = nl.sum(x_sb * x_sb, axis=[1], keepdims=True) / float(hidden)
            inv_rms = nl.rsqrt(sq_mean + eps)
            norm_sb = x_sb * inv_rms * w_sb

            row_amax = nl.max(nl.abs(norm_sb), axis=[1], keepdims=True)
            row_scale = nl.maximum(row_amax / FP8_E4M3FN_MAX, 1e-12)
            scaled_sb = norm_sb / row_scale

            q_sb = nl.ndarray((p_max, hidden), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.tensor_copy(dst=q_sb, src=scaled_sb)

            nisa.dma_copy(
                dst=q_out_hbm[row_off : row_off + p_max, :],
                src=q_sb,
                oob_mode=nisa.oob_mode.skip,
            )
            nisa.dma_copy(
                dst=scale_out_hbm[row_off : row_off + p_max, :],
                src=row_scale,
                oob_mode=nisa.oob_mode.skip,
            )

        return q_out_hbm, scale_out_hbm

    return nki.jit(_fused_rmsnorm_quant_kernel)


fused_rmsnorm_quant_nki: Any = _define_fused_rmsnorm_quant_nki_kernel()


def simulate_fused_rmsnorm_quant(
    x: NDArray[np.float32],
    weight: NDArray[np.float32],
    *,
    eps: float = 1e-6,
) -> tuple[NDArray[Any], NDArray[np.float32]]:
    """Run real `nki.simulate` for `fused_rmsnorm_quant_nki`. Requires official NKI SDK."""
    if not is_nki_sdk_available() or fused_rmsnorm_quant_nki is None:
        raise RuntimeError(
            "AWS Neuron NKI SDK (`nki.simulate`) is not installed in this environment."
        )
    nki = importlib.import_module("nki")

    q_out, scales = nki.simulate(
        fused_rmsnorm_quant_nki,
        x,
        weight.reshape(1, -1),
        eps=eps,
    )
    return np.asarray(q_out), np.asarray(scales, dtype=np.float32).squeeze(-1)
