# SPDX-License-Identifier: Apache-2.0
"""Primitive #2: FlashAttention GQA Split-KV (Global, Sliding Window, FP8 KV, MLA Absorption)."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from nki_box.kernels.dispatch import is_nki_sdk_available

FP8_E4M3FN_MAX = 448.0


def _build_fp8_e4m3fn_lut() -> NDArray[np.float32]:
    """Exact 256-entry OCP FP8 E4M3FN decode LUT (bias=7, no Inf, 0x7F/0xFF=NaN)."""
    lut = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0:
            val = sign * (mant * (2.0**-9))
        elif exp == 15 and mant == 7:
            val = float("nan")
        else:
            val = sign * math.ldexp(1.0 + mant / 8.0, exp - 7)
        lut[code] = np.float32(val)
    return lut


FP8_E4M3FN_LUT: NDArray[np.float32] = _build_fp8_e4m3fn_lut()


@dataclass(frozen=True, slots=True)
class Fp8Tensor:
    """OCP FP8 E4M3FN quantized tensor paired with per-group FP32 scale factors."""

    data_u8: NDArray[np.uint8]
    scales: NDArray[np.float32]


def quantize_fp8_e4m3fn(
    tensor: NDArray[np.floating[Any]],
    *,
    scale_axis: tuple[int, ...] | None = None,
) -> Fp8Tensor:
    """Quantize floating-point tensor into OCP FP8 E4M3FN uint8 codes + FP32 scales."""
    x = np.asarray(tensor, dtype=np.float64)
    if scale_axis is None:
        amax = np.array(np.max(np.abs(x)) if x.size else 0.0, dtype=np.float64)
        scales = np.maximum(amax / FP8_E4M3FN_MAX, 1e-12)
        scaled = x / scales
    else:
        amax = np.max(np.abs(x), axis=scale_axis, keepdims=True)
        scales = np.maximum(amax / FP8_E4M3FN_MAX, 1e-12)
        scaled = x / scales

    sign_bit = np.signbit(scaled).astype(np.uint8) << np.uint8(7)
    mag = np.minimum(np.abs(scaled), FP8_E4M3FN_MAX)
    codes = np.zeros(scaled.shape, dtype=np.uint8)

    is_nan = np.isnan(scaled)
    # Subnormal range: mag < 2^-6 = 0.015625 -> mantissa in 0..8
    sub_mask = (~is_nan) & (mag < 2.0**-6)
    if np.any(sub_mask):
        q_sub = np.rint(mag[sub_mask] * (2.0**9)).astype(np.int32)
        # q_sub == 8 promotes cleanly into smallest normal (exp=1, mant=0)
        promoted = q_sub >= 8
        sub_codes = np.where(promoted, np.uint8(1 << 3), q_sub.astype(np.uint8))
        codes[sub_mask] = sub_codes

    norm_mask = (~is_nan) & (~sub_mask) & (mag > 0.0)
    if np.any(norm_mask):
        vals = mag[norm_mask]
        exp_unbiased = np.floor(np.log2(vals)).astype(np.int32)
        exp_unbiased = np.clip(exp_unbiased, -6, 8)
        frac = vals / np.ldexp(np.ones_like(vals), exp_unbiased) - 1.0
        mant = np.rint(frac * 8.0).astype(np.int32)
        carry = mant >= 8
        exp_unbiased = exp_unbiased + carry.astype(np.int32)
        mant = np.where(carry, 0, mant)
        exp_biased = np.clip(exp_unbiased + 7, 1, 15)
        # Clamp max normal to (exp=15, mant=6) = 448.0 (0x7F is NaN!)
        overflow = (exp_biased == 15) & (mant >= 7)
        mant = np.where(overflow, 6, mant)
        codes[norm_mask] = ((exp_biased << 3) | mant).astype(np.uint8)

    codes = np.where(is_nan, np.uint8(0x7F), (sign_bit | codes).astype(np.uint8))
    return Fp8Tensor(data_u8=codes, scales=scales.astype(np.float32))


def dequantize_fp8_e4m3fn(fp8_tensor: Fp8Tensor) -> NDArray[np.float32]:
    """Dequantize OCP FP8 E4M3FN uint8 codes back to FP32."""
    decoded = FP8_E4M3FN_LUT[fp8_tensor.data_u8]
    return np.asarray(decoded * fp8_tensor.scales, dtype=np.float32)


def reference_flash_attn_gqa_split_kv(
    q: NDArray[np.floating[Any]],
    k: NDArray[np.floating[Any]],
    v: NDArray[np.floating[Any]],
    *,
    causal: bool = True,
    sliding_window: int | None = None,
    kv_cache_dtype: Literal["bf16", "fp8_e4m3"] = "bf16",
    num_kv_splits: int = 1,
    scale: float | None = None,
) -> NDArray[np.float32]:
    """Exact NumPy golden reference for FlashAttention GQA with Split-KV, Sliding Window, and FP8 KV.

    Args:
        q: Query tensor `[B, H_q, S_q, D]`.
        k: Key tensor `[B, H_kv, S_kv, D]`.
        v: Value tensor `[B, H_kv, S_kv, D]`.
        causal: Apply causal masking aligned to the right edge (`query_pos = S_kv - S_q + i`).
        sliding_window: Optional sliding window size `W` (`key_pos > query_pos - W`).
        kv_cache_dtype: `"bf16"` or `"fp8_e4m3"` (simulates OCP FP8 E4M3FN KV storage).
        num_kv_splits: Number of KV sequence partitions merged via exact online log-sum-exp.
        scale: Optional softmax scaling factor (defaults to `1 / sqrt(D)`).
    """
    q_f = np.asarray(q, dtype=np.float64)
    k_f = np.asarray(k, dtype=np.float64)
    v_f = np.asarray(v, dtype=np.float64)

    if q_f.ndim != 4 or k_f.ndim != 4 or v_f.ndim != 4:
        raise ValueError("q, k, v must be 4D tensors [B, H, S, D].")
    bsz, h_q, s_q, head_dim = q_f.shape
    bsz_k, h_kv, s_kv, head_dim_k = k_f.shape
    if bsz != bsz_k or head_dim != head_dim_k or v_f.shape != (bsz, h_kv, s_kv, head_dim):
        raise ValueError(f"Incompatible shapes: q={q_f.shape}, k={k_f.shape}, v={v_f.shape}")
    if h_q % h_kv != 0:
        raise ValueError(f"GQA requires H_q ({h_q}) divisible by H_kv ({h_kv}).")
    if num_kv_splits < 1:
        raise ValueError(f"num_kv_splits must be >= 1, got {num_kv_splits}")
    if sliding_window is not None and sliding_window < 1:
        raise ValueError(f"sliding_window must be >= 1, got {sliding_window}")

    if kv_cache_dtype == "fp8_e4m3":
        k_q = quantize_fp8_e4m3fn(k_f, scale_axis=(2, 3))
        v_q = quantize_fp8_e4m3fn(v_f, scale_axis=(2, 3))
        k_f = dequantize_fp8_e4m3fn(k_q).astype(np.float64)
        v_f = dequantize_fp8_e4m3fn(v_q).astype(np.float64)

    group_size = h_q // h_kv
    k_rep = np.repeat(k_f, group_size, axis=1)
    v_rep = np.repeat(v_f, group_size, axis=1)

    sm_scale = (1.0 / math.sqrt(head_dim)) if scale is None else scale
    query_positions = np.arange(s_kv - s_q, s_kv, dtype=np.int64)[:, None]

    # Split-KV online log-sum-exp accumulator across `num_kv_splits` sequence chunks
    splits = np.array_split(np.arange(s_kv, dtype=np.int64), min(num_kv_splits, s_kv))
    running_max = np.full((bsz, h_q, s_q, 1), -np.inf, dtype=np.float64)
    running_sum = np.zeros((bsz, h_q, s_q, 1), dtype=np.float64)
    running_out = np.zeros((bsz, h_q, s_q, head_dim), dtype=np.float64)

    for split_indices in splits:
        if split_indices.size == 0:
            continue
        k_chunk = k_rep[:, :, split_indices, :]
        v_chunk = v_rep[:, :, split_indices, :]
        scores = np.einsum("bhqd,bhkd->bhqk", q_f, k_chunk) * sm_scale

        key_positions = split_indices[None, :]
        valid_mask = np.ones((s_q, split_indices.size), dtype=bool)
        if causal:
            valid_mask &= key_positions <= query_positions
        if sliding_window is not None:
            valid_mask &= key_positions > (query_positions - sliding_window)

        masked_scores = np.where(valid_mask[None, None, :, :], scores, -np.inf)
        chunk_max = np.max(masked_scores, axis=-1, keepdims=True)
        has_valid = np.isfinite(chunk_max)

        # Safe exp: positions with all -inf in this chunk contribute 0
        safe_max = np.where(has_valid, chunk_max, 0.0)
        exp_scores = np.where(
            valid_mask[None, None, :, :],
            np.exp(masked_scores - safe_max),
            0.0,
        )
        chunk_sum = np.sum(exp_scores, axis=-1, keepdims=True)
        chunk_out = np.einsum("bhqk,bhkd->bhqd", exp_scores, v_chunk)

        new_max = np.maximum(running_max, chunk_max)
        new_max_safe = np.where(np.isfinite(new_max), new_max, 0.0)
        prev_scale = np.where(
            np.isfinite(running_max),
            np.exp(running_max - new_max_safe),
            0.0,
        )
        cur_scale = np.where(
            has_valid,
            np.exp(chunk_max - new_max_safe),
            0.0,
        )

        running_out = running_out * prev_scale + chunk_out * cur_scale
        running_sum = running_sum * prev_scale + chunk_sum * cur_scale
        running_max = new_max

    safe_denom = np.where(running_sum > 0.0, running_sum, 1.0)
    out = np.where(running_sum > 0.0, running_out / safe_denom, 0.0)
    return out.astype(np.float32)


def reference_mla_absorbed_attention(
    q_nope: NDArray[np.floating[Any]],
    q_rope: NDArray[np.floating[Any]],
    c_kv: NDArray[np.floating[Any]],
    k_pe: NDArray[np.floating[Any]],
    w_uk: NDArray[np.floating[Any]],
    w_uv: NDArray[np.floating[Any]],
    *,
    causal: bool = True,
    sliding_window: int | None = None,
    scale: float | None = None,
) -> NDArray[np.float32]:
    """DeepSeek-style Multi-Head Latent Attention (MLA) with low-rank KV weight absorption.

    Absorbs `W_uk` into `q_nope` so attention operates directly on compressed latent `c_kv`
    without materializing full `[B, H, S_kv, d_nope]` / `[B, H, S_kv, d_v]` KV tensors in HBM.

    Shapes:
        q_nope: `[B, H, S_q, d_nope]`
        q_rope: `[B, H, S_q, d_rope]`
        c_kv: `[B, S_kv, d_latent]`
        k_pe: `[B, S_kv, d_rope]`
        w_uk: `[H, d_nope, d_latent]`
        w_uv: `[H, d_v, d_latent]`
    """
    qn = np.asarray(q_nope, dtype=np.float64)
    qr = np.asarray(q_rope, dtype=np.float64)
    ckv = np.asarray(c_kv, dtype=np.float64)
    kpe = np.asarray(k_pe, dtype=np.float64)
    wuk = np.asarray(w_uk, dtype=np.float64)
    wuv = np.asarray(w_uv, dtype=np.float64)

    _, _, s_q, d_nope = qn.shape
    d_rope = qr.shape[-1]
    s_kv = ckv.shape[1]
    sm_scale = (1.0 / math.sqrt(d_nope + d_rope)) if scale is None else scale

    # Absorb W_uk into queries: [B, H, S_q, d_latent]
    q_absorbed = np.einsum("bhqn,hnd->bhqd", qn, wuk)
    scores_nope = np.einsum("bhqd,bsd->bhqs", q_absorbed, ckv)
    scores_rope = np.einsum("bhqr,bsr->bhqs", qr, kpe)
    scores = (scores_nope + scores_rope) * sm_scale

    query_positions = np.arange(s_kv - s_q, s_kv, dtype=np.int64)[:, None]
    key_positions = np.arange(s_kv, dtype=np.int64)[None, :]
    valid_mask = np.ones((s_q, s_kv), dtype=bool)
    if causal:
        valid_mask &= key_positions <= query_positions
    if sliding_window is not None:
        valid_mask &= key_positions > (query_positions - sliding_window)

    masked_scores = np.where(valid_mask[None, None, :, :], scores, -np.inf)
    max_s = np.max(masked_scores, axis=-1, keepdims=True)
    safe_max = np.where(np.isfinite(max_s), max_s, 0.0)
    probs = np.where(valid_mask[None, None, :, :], np.exp(masked_scores - safe_max), 0.0)
    denom = np.sum(probs, axis=-1, keepdims=True)
    probs = np.where(denom > 0.0, probs / np.where(denom > 0.0, denom, 1.0), 0.0)

    latent_ctx = np.einsum("bhqs,bsd->bhqd", probs, ckv)
    out = np.einsum("bhqd,hvd->bhqv", latent_ctx, wuv)
    return np.asarray(out, dtype=np.float32)


def reference_mla_unabsorbed_attention(
    q_nope: NDArray[np.floating[Any]],
    q_rope: NDArray[np.floating[Any]],
    c_kv: NDArray[np.floating[Any]],
    k_pe: NDArray[np.floating[Any]],
    w_uk: NDArray[np.floating[Any]],
    w_uv: NDArray[np.floating[Any]],
    *,
    causal: bool = True,
    sliding_window: int | None = None,
    scale: float | None = None,
) -> NDArray[np.float32]:
    """Explicitly decompressed MLA oracle used to prove mathematical identity of absorbed MLA."""
    qn = np.asarray(q_nope, dtype=np.float64)
    qr = np.asarray(q_rope, dtype=np.float64)
    ckv = np.asarray(c_kv, dtype=np.float64)
    kpe = np.asarray(k_pe, dtype=np.float64)
    wuk = np.asarray(w_uk, dtype=np.float64)
    wuv = np.asarray(w_uv, dtype=np.float64)

    _, h_dim, s_q, d_nope = qn.shape
    d_rope = qr.shape[-1]
    s_kv = ckv.shape[1]
    sm_scale = (1.0 / math.sqrt(d_nope + d_rope)) if scale is None else scale

    k_nope = np.einsum("bsd,hnd->bhsn", ckv, wuk)
    v_full = np.einsum("bsd,hvd->bhsv", ckv, wuv)
    k_pe_rep = np.broadcast_to(kpe[:, None, :, :], (ckv.shape[0], h_dim, s_kv, d_rope))

    q_cat = np.concatenate([qn, qr], axis=-1)
    k_cat = np.concatenate([k_nope, k_pe_rep], axis=-1)
    scores = np.einsum("bhqd,bhkd->bhqk", q_cat, k_cat) * sm_scale

    query_positions = np.arange(s_kv - s_q, s_kv, dtype=np.int64)[:, None]
    key_positions = np.arange(s_kv, dtype=np.int64)[None, :]
    valid_mask = np.ones((s_q, s_kv), dtype=bool)
    if causal:
        valid_mask &= key_positions <= query_positions
    if sliding_window is not None:
        valid_mask &= key_positions > (query_positions - sliding_window)

    masked_scores = np.where(valid_mask[None, None, :, :], scores, -np.inf)
    max_s = np.max(masked_scores, axis=-1, keepdims=True)
    safe_max = np.where(np.isfinite(max_s), max_s, 0.0)
    probs = np.where(valid_mask[None, None, :, :], np.exp(masked_scores - safe_max), 0.0)
    denom = np.sum(probs, axis=-1, keepdims=True)
    probs = np.where(denom > 0.0, probs / np.where(denom > 0.0, denom, 1.0), 0.0)
    out = np.einsum("bhqs,bhsv->bhqv", probs, v_full)
    return np.asarray(out, dtype=np.float32)


def _define_flash_attn_nki_kernel() -> Any:
    """Construct the real `@nki.jit` FlashAttention GQA Split-KV kernel when NKI SDK is present."""
    if not is_nki_sdk_available():
        return None

    nki = importlib.import_module("nki")
    nisa = importlib.import_module("nki.isa")
    nl = importlib.import_module("nki.language")

    def _flash_attn_gqa_split_kv_kernel(
        q_t_hbm: Any,
        k_t_hbm: Any,
        v_hbm: Any,
        scale: float,
    ) -> Any:
        """Tiled FlashAttention kernel (`Q_T[D, S_q]`, `K_T[D, S_kv]`, `V[S_kv, D]`) in NKI 0.8.1."""
        head_dim, s_q = q_t_hbm.shape
        _, s_kv = k_t_hbm.shape

        q_t_f32_sb = nl.ndarray((head_dim, s_q), dtype=nl.float32, buffer=nl.sbuf)
        k_t_f32_sb = nl.ndarray((head_dim, s_kv), dtype=nl.float32, buffer=nl.sbuf)
        v_f32_sb = nl.ndarray((s_kv, head_dim), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_t_f32_sb, src=q_t_hbm)
        nisa.dma_copy(dst=k_t_f32_sb, src=k_t_hbm)
        nisa.dma_copy(dst=v_f32_sb, src=v_hbm)

        q_t_sb = nl.ndarray((head_dim, s_q), dtype=nl.bfloat16, buffer=nl.sbuf)
        k_t_sb = nl.ndarray((head_dim, s_kv), dtype=nl.bfloat16, buffer=nl.sbuf)
        v_sb = nl.ndarray((s_kv, head_dim), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=q_t_sb, src=q_t_f32_sb)
        nisa.tensor_copy(dst=k_t_sb, src=k_t_f32_sb)
        nisa.tensor_copy(dst=v_sb, src=v_f32_sb)

        # Q @ K^T = q_t_sb.T @ k_t_sb -> [S_q, S_kv]
        qk_psum = nl.ndarray((s_q, s_kv), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=qk_psum, stationary=q_t_sb, moving=k_t_sb)
        qk_sb = nl.ndarray((s_q, s_kv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qk_sb, src=qk_psum)
        nisa.tensor_scalar(dst=qk_sb, data=qk_sb, op0=nl.multiply, operand0=scale)

        # Numerically stable softmax across free axis 1
        row_max = nl.ndarray((s_q, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=row_max, op=nl.max, data=qk_sb, axis=1, keepdims=True)
        shifted = nl.ndarray((s_q, s_kv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=shifted, data=qk_sb, op0=nl.subtract, operand0=row_max)
        exp_scores = nl.ndarray((s_q, s_kv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=exp_scores, op=nl.exp, data=shifted)

        row_sum = nl.ndarray((s_q, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=row_sum, op=nl.add, data=exp_scores, axis=1, keepdims=True)
        inv_sum = nl.ndarray((s_q, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv_sum, data=row_sum)

        probs_f32 = nl.ndarray((s_q, s_kv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=probs_f32, data=exp_scores, op0=nl.multiply, operand0=inv_sum)

        # Transpose probs [S_q, S_kv] -> probs_t [S_kv, S_q] for nc_matmul(probs_t, V)
        probs_bf16 = nl.ndarray((s_q, s_kv), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=probs_bf16, src=probs_f32)
        probs_t_psum = nl.ndarray((s_kv, s_q), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=probs_t_psum, data=probs_bf16)
        probs_t_sb = nl.ndarray((s_kv, s_q), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=probs_t_sb, src=probs_t_psum)

        # P @ V = probs_t_sb.T @ v_sb -> [S_q, D]
        out_psum = nl.ndarray((s_q, head_dim), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=out_psum, stationary=probs_t_sb, moving=v_sb)
        out_sb = nl.ndarray((s_q, head_dim), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_sb, src=out_psum)

        out_hbm = nl.ndarray((s_q, head_dim), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out_hbm, src=out_sb)
        return out_hbm

    return nki.jit(_flash_attn_gqa_split_kv_kernel)


flash_attn_gqa_split_kv_nki: Any = _define_flash_attn_nki_kernel()


def simulate_flash_attn_single_head(
    q: NDArray[np.float32],
    k: NDArray[np.float32],
    v: NDArray[np.float32],
    *,
    scale: float | None = None,
) -> NDArray[np.float32]:
    """Run real `nki.simulate` for single-head FlashAttention tile. Requires official NKI SDK."""
    if not is_nki_sdk_available() or flash_attn_gqa_split_kv_nki is None:
        raise RuntimeError(
            "AWS Neuron NKI SDK (`nki.simulate`) is not installed in this environment."
        )
    nki = importlib.import_module("nki")

    sm_scale = (1.0 / math.sqrt(q.shape[-1])) if scale is None else scale
    q_t = np.ascontiguousarray(q.T.astype(np.float32))
    k_t = np.ascontiguousarray(k.T.astype(np.float32))
    v_f32 = np.ascontiguousarray(v.astype(np.float32))
    sim_fn = nki.simulate(flash_attn_gqa_split_kv_nki)
    out = sim_fn(q_t, k_t, v_f32, sm_scale)
    return np.asarray(out, dtype=np.float32)
