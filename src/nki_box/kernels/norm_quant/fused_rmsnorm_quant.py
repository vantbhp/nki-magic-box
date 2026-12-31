# SPDX-License-Identifier: Apache-2.0
"""Primitive #4: Fused RMSNorm + Dynamic FP8 (e4m3fn) / Block-32 MXFP8 Quantization inside SBUF."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from nki_box.contracts.hardware import SiliconGen
from nki_box.contracts.kernel import AllocatorMode
from nki_box.kernels.attn.flash_attn_gqa_split_kv import (
    FP8_E4M3FN_LUT,
    FP8_E4M3FN_MAX,
    dequantize_fp8_e4m3fn,
    quantize_fp8_e4m3fn,
)
from nki_box.kernels.dispatch import build_compile_config, is_nki_sdk_available
from nki_box.kernels.mxfp4.format_ocp import (
    E8M0_EXPONENT_BIAS,
    E8M0_NAN_CODE,
    OCP_MXFP4_BLOCK_SIZE,
    build_lut256_tables,
)
from nki_box.kernels.nkilib_adapter import NkilibProbeResult, resolve_nkilib_callable

MXFP8_EMAX = 8  # Largest power-of-two in FP8 E4M3FN is 2^8 = 256.0 (max finite = 448.0).
# Trainium2 NeuronCore-v3 `nl.float8_e4m3` hardware maximum finite magnitude (IEEE/trn2 exponent max).
TRN2_FP8_E4M3_MAX = 240.0


def validate_rmsnorm_quant_shapes(num_rows: int, hidden: int) -> tuple[int, int]:
    """Validate `(num_rows, hidden)` tiling preconditions so no trailing rows are silently truncated."""
    if num_rows <= 0 or hidden <= 0:
        raise ValueError(f"Expected positive (num_rows, hidden), got ({num_rows}, {hidden})")
    p_max = min(num_rows, 128)
    if num_rows % p_max != 0:
        raise ValueError(
            f"num_rows ({num_rows}) must be divisible by partition tile p_max ({p_max}) "
            "to prevent silent trailing-row truncation."
        )
    return p_max, num_rows // p_max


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
    fp8_max: float = TRN2_FP8_E4M3_MAX,
) -> FusedRmsNormQuantOutput:
    """Exact NumPy golden oracle for fused RMSNorm + dynamic FP8 (`trn2` `240.0` ceiling) or block-32 MXFP8.

    Args:
        x: Activation tensor `[..., H]`.
        weight: RMSNorm gain vector `[H]`.
        eps: Variance epsilon for numerical stability.
        mode: `"fp8_e4m3"` (per-row FP32 scale) or `"mxfp8"` (block-32 E8M0 shared scales).
        block_size: Block length along last axis for `"mxfp8"` (default 32).
        fp8_max: Maximum representable FP8 magnitude (defaults to `TRN2_FP8_E4M3_MAX = 240.0`
            matching Trainium2 `nl.float8_e4m3` hardware).
    """
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    if x64.ndim < 1 or w64.ndim != 1 or x64.shape[-1] != w64.shape[0]:
        raise ValueError(f"Expected x[..., H] and weight[H], got x={x64.shape}, w={w64.shape}")

    rms_inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    norm_f64 = x64 * rms_inv * w64
    norm_f32 = norm_f64.astype(np.float32)

    if mode == "fp8_e4m3":
        fp8_res = quantize_fp8_e4m3fn(norm_f64, scale_axis=(-1,), max_val=fp8_max)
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


_RMSNORM_QUANT_KERNEL_CACHE: dict[AllocatorMode, Any] = {}


def _define_fused_rmsnorm_quant_nki_kernel(
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> Any:
    """Construct `@nki.jit(compile_config=...)` fused RMSNorm + FP8 quantization kernel in SBUF."""
    if not is_nki_sdk_available():
        return None

    nki = importlib.import_module("nki")
    nisa = importlib.import_module("nki.isa")
    nl = importlib.import_module("nki.language")
    compile_cfg = build_compile_config(allocator_mode, target=SiliconGen.TRN2)

    def _fused_rmsnorm_quant_kernel(
        x_hbm: Any,
        weight_rep_hbm: Any,
        eps: float = 1e-6,
    ) -> tuple[Any, Any]:
        """Fused RMSNorm + per-row dynamic FP8 quantization completely inside SBUF (NKI 0.8.1)."""
        num_rows, hidden = x_hbm.shape
        if num_rows <= 0 or hidden <= 0:
            raise ValueError(
                f"Expected positive shape (num_rows, hidden), got ({num_rows}, {hidden})"
            )
        p_max = min(num_rows, 128)
        if num_rows % p_max != 0:
            raise ValueError(
                f"num_rows ({num_rows}) must be divisible by partition tile p_max ({p_max}) "
                "to prevent silent trailing-row truncation."
            )
        num_tiles = num_rows // p_max

        q_out_hbm = nl.ndarray((num_rows, hidden), dtype=nl.float32, buffer=nl.shared_hbm)
        scale_out_hbm = nl.ndarray((num_rows, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        w_sb = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=w_sb, src=weight_rep_hbm[0:p_max, 0:hidden])

        inv_hidden = 1.0 / float(hidden)
        fp8_max = float(TRN2_FP8_E4M3_MAX)
        inv_fp8_max = 1.0 / fp8_max

        for tile_idx in range(num_tiles):
            row_off = tile_idx * p_max
            x_sb = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sb, src=x_hbm[row_off : row_off + p_max, 0:hidden])

            x_sq = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=x_sq, data1=x_sb, data2=x_sb, op=nl.multiply)

            sq_sum = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=sq_sum, op=nl.add, data=x_sq, axis=1, keepdims=True)
            sq_mean_eps = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=sq_mean_eps,
                data=sq_sum,
                op0=nl.multiply,
                operand0=inv_hidden,
                op1=nl.add,
                operand1=eps,
            )

            inv_rms = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=inv_rms, op=nl.rsqrt, data=sq_mean_eps)

            norm_unweighted = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=norm_unweighted, data=x_sb, op0=nl.multiply, operand0=inv_rms)
            norm_sb = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=norm_sb, data1=norm_unweighted, data2=w_sb, op=nl.multiply)

            abs_sb = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=abs_sb, op=nl.abs, data=norm_sb)
            row_amax = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=row_amax, op=nl.max, data=abs_sb, axis=1, keepdims=True)

            row_scale_raw = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=row_scale_raw,
                data=row_amax,
                op0=nl.multiply,
                operand0=inv_fp8_max,
                op1=nl.maximum,
                operand1=1e-12,
            )

            inv_scale = nl.ndarray((p_max, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=inv_scale, data=row_scale_raw)
            scaled_sb = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=scaled_sb, data=norm_sb, op0=nl.multiply, operand0=inv_scale)

            # Clamp explicitly into [-240.0, 240.0] before nl.float8_e4m3 cast to avoid Trn2 NaN/overflow
            clamped_hi = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=clamped_hi, data=scaled_sb, op0=nl.minimum, operand0=fp8_max)
            clamped_sb = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=clamped_sb, data=clamped_hi, op0=nl.maximum, operand0=-fp8_max)

            q_fp8_sb = nl.ndarray((p_max, hidden), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.tensor_copy(dst=q_fp8_sb, src=clamped_sb)
            q_f32_sb = nl.ndarray((p_max, hidden), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=q_f32_sb, src=q_fp8_sb)

            nisa.dma_copy(dst=q_out_hbm[row_off : row_off + p_max, 0:hidden], src=q_f32_sb)
            nisa.dma_copy(dst=scale_out_hbm[row_off : row_off + p_max, 0:1], src=row_scale_raw)

        return q_out_hbm, scale_out_hbm

    return nki.jit(compile_config=compile_cfg)(_fused_rmsnorm_quant_kernel)


def get_fused_rmsnorm_quant_nki_kernel(
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> Any:
    """Return cached `@nki.jit(compile_config=...)` fused RMSNorm + FP8 quant kernel."""
    if not is_nki_sdk_available():
        return None
    if allocator_mode not in _RMSNORM_QUANT_KERNEL_CACHE:
        _RMSNORM_QUANT_KERNEL_CACHE[allocator_mode] = _define_fused_rmsnorm_quant_nki_kernel(
            allocator_mode
        )
    return _RMSNORM_QUANT_KERNEL_CACHE[allocator_mode]


fused_rmsnorm_quant_nki: Any = get_fused_rmsnorm_quant_nki_kernel(AllocatorMode.COLORING)


def simulate_fused_rmsnorm_quant(
    x: NDArray[np.float32],
    weight: NDArray[np.float32],
    *,
    eps: float = 1e-6,
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> tuple[NDArray[Any], NDArray[np.float32]]:
    """Run real `nki.simulate` for `fused_rmsnorm_quant_nki`. Requires official NKI SDK."""
    if x.ndim != 2 or weight.ndim != 1 or x.shape[1] != weight.size:
        raise ValueError(f"Expected x[num_rows, H] and weight[H], got x={x.shape}, w={weight.shape}")
    p_max, _ = validate_rmsnorm_quant_shapes(x.shape[0], x.shape[1])

    kernel = get_fused_rmsnorm_quant_nki_kernel(allocator_mode)
    if not is_nki_sdk_available() or kernel is None:
        raise RuntimeError(
            "AWS Neuron NKI SDK (`nki.simulate`) is not installed in this environment."
        )
    nki = importlib.import_module("nki")

    w_rep = np.broadcast_to(weight.astype(np.float32)[None, :], (p_max, weight.size)).copy()
    sim_fn = nki.simulate(kernel)
    q_out, scales = sim_fn(np.ascontiguousarray(x.astype(np.float32)), w_rep, float(eps))
    return np.asarray(q_out, dtype=np.float32), np.asarray(scales, dtype=np.float32).squeeze(-1)
