# SPDX-License-Identifier: Apache-2.0
"""Primitive #2: Tiled GQA FlashAttention (Causal, Online Softmax) & Split-KV / MLA Oracles.

Kernel scope boundary:
  - `_flash_attn_gqa_split_kv_kernel` (`@nki.jit`) implements single-core tiled FlashAttention
    across K/V sequence blocks (`kv_block_size <= 128`) with online log-sum-exp softmax,
    GQA head-group mapping (`H_q % H_kv == 0`), and `nisa.affine_select` causal masking.
  - Multi-split Split-KV cross-core LSE reduction (`num_kv_splits > 1`), sliding-window masking,
    FP8 KV quantization, and MLA low-rank absorption are implemented in the NumPy reference
    oracles below; cross-core Split-KV reduction is a separate reduction stage / host boundary
    outside the single-core SBUF kernel.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from nki_box.contracts.hardware import SiliconGen
from nki_box.contracts.kernel import AllocatorMode
from nki_box.kernels.dispatch import build_compile_config, is_nki_sdk_available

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
    max_val: float = FP8_E4M3FN_MAX,
) -> Fp8Tensor:
    """Quantize floating-point tensor into OCP FP8 E4M3FN uint8 codes + FP32 scales."""
    if max_val <= 0.0 or max_val > FP8_E4M3FN_MAX:
        raise ValueError(f"max_val must be in (0, {FP8_E4M3FN_MAX}], got {max_val}")
    x = np.asarray(tensor, dtype=np.float64)
    if scale_axis is None:
        amax = np.array(np.max(np.abs(x)) if x.size else 0.0, dtype=np.float64)
        scales = np.maximum(amax / max_val, 1e-12)
        scaled = x / scales
    else:
        amax = np.max(np.abs(x), axis=scale_axis, keepdims=True)
        scales = np.maximum(amax / max_val, 1e-12)
        scaled = x / scales

    sign_bit = np.signbit(scaled).astype(np.uint8) << np.uint8(7)
    mag = np.minimum(np.abs(scaled), max_val)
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


_FLASH_ATTN_KERNEL_CACHE: dict[AllocatorMode, Any] = {}


def validate_flash_attn_gqa_shapes(
    h_q: int,
    h_kv: int,
    head_dim: int,
    s_q: int,
    s_kv: int,
    kv_block_size: int = 64,
) -> tuple[int, int, int, int]:
    """Validate GQA FlashAttention tiling divisibility so no trailing tokens are silently dropped."""
    if head_dim <= 0 or head_dim > 128:
        raise ValueError(f"head_dim must be in [1, 128], got {head_dim}")
    if h_q <= 0 or h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f"GQA requires positive H_q ({h_q}) divisible by H_kv ({h_kv}).")
    if kv_block_size <= 0 or kv_block_size > 128:
        raise ValueError(f"kv_block_size must be in [1, 128], got {kv_block_size}")
    if s_q <= 0 or s_kv <= 0:
        raise ValueError(f"Sequence lengths must be positive, got S_q={s_q}, S_kv={s_kv}")
    q_tile = min(s_q, 128)
    kv_tile = min(s_kv, min(kv_block_size, 128))
    if s_q % q_tile != 0:
        raise ValueError(
            f"S_q ({s_q}) must be divisible by q_tile ({q_tile}) to prevent silent query truncation."
        )
    if s_kv % kv_tile != 0:
        raise ValueError(
            f"S_kv ({s_kv}) must be divisible by kv_tile ({kv_tile}) to prevent silent KV truncation."
        )
    return q_tile, s_q // q_tile, kv_tile, s_kv // kv_tile


def _define_flash_attn_nki_kernel(
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> Any:
    """Construct `@nki.jit(compile_config=...)` tiled GQA FlashAttention kernel with causal mask."""
    if not is_nki_sdk_available():
        return None

    nki = importlib.import_module("nki")
    nisa = importlib.import_module("nki.isa")
    nl = importlib.import_module("nki.language")
    compile_cfg = build_compile_config(allocator_mode, target=SiliconGen.TRN2)

    def _flash_attn_gqa_split_kv_kernel(
        q_t_hbm: Any,
        k_t_hbm: Any,
        v_hbm: Any,
        scale: float,
        causal: bool = True,
        kv_block_size: int = 64,
    ) -> Any:
        """Single-core tiled GQA FlashAttention kernel with online softmax & causal mask (NKI 0.8.1).

        Implements:
          - GQA head-group mapping: `H_q` query heads share `H_kv` KV heads (`H_q % H_kv == 0`).
          - K/V block tiling: streams K/V chunks of length `kv_block_size <= 128` through SBUF
            with FlashAttention online max / sum / output rescaling.
          - Causal masking: right-aligned (`query_pos = S_kv - S_q + q_idx`, valid iff
            `key_pos <= query_pos`) via GpSimd `nisa.affine_select` + compile-time upper-triangle
            block skip.

        Boundary note:
          - Cross-core Split-KV reduction (`num_kv_splits > 1`) is NOT fused inside this single-core
            SBUF kernel; partial LSE merging across splits is handled at a downstream reduction
            stage / host boundary (see `reference_flash_attn_gqa_split_kv`).

        Args:
            q_t_hbm: Query tensor `[H_q, D, S_q]` (`float32`, `D <= 128`).
            k_t_hbm: Key tensor `[H_kv, D, S_kv]` (`float32`, `S_kv % kv_block_size == 0`).
            v_hbm: Value tensor `[H_kv, S_kv, D]` (`float32`).
            scale: Softmax scale factor (`1 / sqrt(D)`).
            causal: Enable right-aligned causal masking.
            kv_block_size: KV block tile size (`<= 128`, divides `S_kv`).
        """
        h_q, head_dim, s_q = q_t_hbm.shape
        h_kv, k_head_dim, s_kv = k_t_hbm.shape
        if head_dim != k_head_dim or head_dim <= 0 or head_dim > 128:
            raise ValueError(
                f"head_dim must match and lie in [1, 128], got q={head_dim}, k={k_head_dim}"
            )
        if h_q <= 0 or h_kv <= 0 or h_q % h_kv != 0:
            raise ValueError(f"GQA requires H_q ({h_q}) divisible by H_kv ({h_kv}).")
        if kv_block_size <= 0 or kv_block_size > 128:
            raise ValueError(f"kv_block_size must be in [1, 128], got {kv_block_size}")
        if s_q <= 0 or s_kv <= 0:
            raise ValueError(f"Sequence lengths must be positive, got S_q={s_q}, S_kv={s_kv}")
        group_size = h_q // h_kv

        q_tile = min(s_q, 128)
        kv_tile = min(s_kv, min(kv_block_size, 128))
        if s_q % q_tile != 0:
            raise ValueError(
                f"S_q ({s_q}) must be divisible by q_tile ({q_tile}) "
                "to prevent silent query-tile truncation."
            )
        if s_kv % kv_tile != 0:
            raise ValueError(
                f"S_kv ({s_kv}) must be divisible by kv_tile ({kv_tile}) "
                "to prevent silent KV-tile truncation."
            )
        num_q_tiles = s_q // q_tile
        num_kv_tiles = s_kv // kv_tile
        mask_neg_val = -1e9

        out_hbm = nl.ndarray((h_q, s_q, head_dim), dtype=nl.float32, buffer=nl.shared_hbm)

        q_t_f32_sb = nl.ndarray((head_dim, q_tile), dtype=nl.float32, buffer=nl.sbuf)
        q_t_sb = nl.ndarray((head_dim, q_tile), dtype=nl.bfloat16, buffer=nl.sbuf)
        k_t_f32_sb = nl.ndarray((head_dim, kv_tile), dtype=nl.float32, buffer=nl.sbuf)
        k_t_sb = nl.ndarray((head_dim, kv_tile), dtype=nl.bfloat16, buffer=nl.sbuf)
        v_f32_sb = nl.ndarray((kv_tile, head_dim), dtype=nl.float32, buffer=nl.sbuf)
        v_sb = nl.ndarray((kv_tile, head_dim), dtype=nl.bfloat16, buffer=nl.sbuf)

        qk_psum = nl.ndarray((q_tile, kv_tile), dtype=nl.float32, buffer=nl.psum)
        qk_sb = nl.ndarray((q_tile, kv_tile), dtype=nl.float32, buffer=nl.sbuf)
        qk_masked_sb = nl.ndarray((q_tile, kv_tile), dtype=nl.float32, buffer=nl.sbuf)
        block_max = nl.ndarray((q_tile, 1), dtype=nl.float32, buffer=nl.sbuf)
        m_new = nl.ndarray((q_tile, 1), dtype=nl.float32, buffer=nl.sbuf)
        m_diff = nl.ndarray((q_tile, 1), dtype=nl.float32, buffer=nl.sbuf)
        alpha = nl.ndarray((q_tile, 1), dtype=nl.float32, buffer=nl.sbuf)
        shifted = nl.ndarray((q_tile, kv_tile), dtype=nl.float32, buffer=nl.sbuf)
        p_scores = nl.ndarray((q_tile, kv_tile), dtype=nl.float32, buffer=nl.sbuf)
        block_sum = nl.ndarray((q_tile, 1), dtype=nl.float32, buffer=nl.sbuf)
        l_scaled = nl.ndarray((q_tile, 1), dtype=nl.float32, buffer=nl.sbuf)
        p_bf16 = nl.ndarray((q_tile, kv_tile), dtype=nl.bfloat16, buffer=nl.sbuf)
        p_t_psum = nl.ndarray((kv_tile, q_tile), dtype=nl.bfloat16, buffer=nl.psum)
        p_t_sb = nl.ndarray((kv_tile, q_tile), dtype=nl.bfloat16, buffer=nl.sbuf)
        pv_psum = nl.ndarray((q_tile, head_dim), dtype=nl.float32, buffer=nl.psum)
        pv_sb = nl.ndarray((q_tile, head_dim), dtype=nl.float32, buffer=nl.sbuf)
        o_scaled = nl.ndarray((q_tile, head_dim), dtype=nl.float32, buffer=nl.sbuf)

        m_running = nl.ndarray((q_tile, 1), dtype=nl.float32, buffer=nl.sbuf)
        l_running = nl.ndarray((q_tile, 1), dtype=nl.float32, buffer=nl.sbuf)
        l_safe = nl.ndarray((q_tile, 1), dtype=nl.float32, buffer=nl.sbuf)
        o_running = nl.ndarray((q_tile, head_dim), dtype=nl.float32, buffer=nl.sbuf)
        inv_l = nl.ndarray((q_tile, 1), dtype=nl.float32, buffer=nl.sbuf)
        out_sb = nl.ndarray((q_tile, head_dim), dtype=nl.float32, buffer=nl.sbuf)

        for kv_h in range(h_kv):
            for g in range(group_size):
                q_h = kv_h * group_size + g
                for q_blk in range(num_q_tiles):
                    q_off = q_blk * q_tile
                    nisa.dma_copy(
                        dst=q_t_f32_sb,
                        src=q_t_hbm[q_h, 0:head_dim, q_off : q_off + q_tile],
                    )
                    nisa.tensor_copy(dst=q_t_sb, src=q_t_f32_sb)

                    nisa.memset(dst=m_running, value=mask_neg_val)
                    nisa.memset(dst=l_running, value=0.0)
                    nisa.memset(dst=o_running, value=0.0)

                    q_pos_start = (s_kv - s_q) + q_off
                    q_pos_max = q_pos_start + q_tile - 1

                    for kv_blk in range(num_kv_tiles):
                        kv_off = kv_blk * kv_tile
                        if causal and kv_off > q_pos_max:
                            continue

                        nisa.dma_copy(
                            dst=k_t_f32_sb,
                            src=k_t_hbm[kv_h, 0:head_dim, kv_off : kv_off + kv_tile],
                        )
                        nisa.dma_copy(
                            dst=v_f32_sb,
                            src=v_hbm[kv_h, kv_off : kv_off + kv_tile, 0:head_dim],
                        )
                        nisa.tensor_copy(dst=k_t_sb, src=k_t_f32_sb)
                        nisa.tensor_copy(dst=v_sb, src=v_f32_sb)

                        # Q @ K^T = q_t_sb.T @ k_t_sb -> [q_tile, kv_tile]
                        nisa.nc_matmul(
                            dst=qk_psum,
                            stationary=q_t_sb,
                            moving=k_t_sb,
                            accumulate=False,
                        )
                        nisa.tensor_copy(dst=qk_sb, src=qk_psum)
                        nisa.tensor_scalar(
                            dst=qk_sb,
                            data=qk_sb,
                            op0=nl.multiply,
                            operand0=scale,
                        )

                        # Right-aligned causal mask on boundary/diagonal tiles via affine_select
                        if causal and (kv_off + kv_tile - 1 > q_pos_start):
                            nisa.affine_select(
                                dst=qk_masked_sb,
                                pattern=[[-1, kv_tile]],
                                channel_multiplier=1,
                                on_true_tile=qk_sb,
                                on_false_value=mask_neg_val,
                                cmp_op=nl.greater_equal,
                                offset=q_pos_start - kv_off,
                            )
                            score_tile = qk_masked_sb
                        else:
                            score_tile = qk_sb

                        # Online FlashAttention softmax update
                        nisa.tensor_reduce(
                            dst=block_max,
                            op=nl.max,
                            data=score_tile,
                            axis=1,
                            keepdims=True,
                        )
                        nisa.tensor_tensor(
                            dst=m_new,
                            data1=m_running,
                            data2=block_max,
                            op=nl.maximum,
                        )
                        nisa.tensor_tensor(
                            dst=m_diff,
                            data1=m_running,
                            data2=m_new,
                            op=nl.subtract,
                        )
                        nisa.activation(dst=alpha, op=nl.exp, data=m_diff)

                        # Subtract m_new directly so masked rows evaluate exp(-1e9) == 0.0 cleanly
                        nisa.tensor_scalar(
                            dst=shifted,
                            data=score_tile,
                            op0=nl.subtract,
                            operand0=m_new,
                        )
                        nisa.activation(dst=p_scores, op=nl.exp, data=shifted)

                        nisa.tensor_reduce(
                            dst=block_sum,
                            op=nl.add,
                            data=p_scores,
                            axis=1,
                            keepdims=True,
                        )
                        nisa.tensor_tensor(
                            dst=l_scaled,
                            data1=l_running,
                            data2=alpha,
                            op=nl.multiply,
                        )
                        nisa.tensor_tensor(
                            dst=l_running,
                            data1=l_scaled,
                            data2=block_sum,
                            op=nl.add,
                        )

                        # P @ V = p_t_sb.T @ v_sb -> [q_tile, D]
                        nisa.tensor_copy(dst=p_bf16, src=p_scores)
                        nisa.nc_transpose(dst=p_t_psum, data=p_bf16)
                        nisa.tensor_copy(dst=p_t_sb, src=p_t_psum)
                        nisa.nc_matmul(
                            dst=pv_psum,
                            stationary=p_t_sb,
                            moving=v_sb,
                            accumulate=False,
                        )
                        nisa.tensor_copy(dst=pv_sb, src=pv_psum)

                        nisa.tensor_scalar(
                            dst=o_scaled,
                            data=o_running,
                            op0=nl.multiply,
                            operand0=alpha,
                        )
                        nisa.tensor_tensor(
                            dst=o_running,
                            data1=o_scaled,
                            data2=pv_sb,
                            op=nl.add,
                        )
                        nisa.tensor_copy(dst=m_running, src=m_new)

                    # Clamp denominator above eps so fully masked rows evaluate 0.0 instead of 0 * Inf = NaN
                    nisa.tensor_scalar(
                        dst=l_safe,
                        data=l_running,
                        op0=nl.maximum,
                        operand0=1e-12,
                    )
                    nisa.reciprocal(dst=inv_l, data=l_safe)
                    nisa.tensor_scalar(
                        dst=out_sb,
                        data=o_running,
                        op0=nl.multiply,
                        operand0=inv_l,
                    )
                    nisa.dma_copy(
                        dst=out_hbm[q_h, q_off : q_off + q_tile, 0:head_dim],
                        src=out_sb,
                    )

        return out_hbm

    return nki.jit(compile_config=compile_cfg)(_flash_attn_gqa_split_kv_kernel)


def get_flash_attn_gqa_nki_kernel(
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> Any:
    """Return cached `@nki.jit(compile_config=...)` tiled GQA FlashAttention kernel."""
    if not is_nki_sdk_available():
        return None
    if allocator_mode not in _FLASH_ATTN_KERNEL_CACHE:
        _FLASH_ATTN_KERNEL_CACHE[allocator_mode] = _define_flash_attn_nki_kernel(allocator_mode)
    return _FLASH_ATTN_KERNEL_CACHE[allocator_mode]


flash_attn_gqa_split_kv_nki: Any = get_flash_attn_gqa_nki_kernel(AllocatorMode.COLORING)


def simulate_flash_attn_gqa(
    q: NDArray[np.float32],
    k: NDArray[np.float32],
    v: NDArray[np.float32],
    *,
    causal: bool = True,
    kv_block_size: int = 64,
    scale: float | None = None,
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> NDArray[np.float32]:
    """Run real `nki.simulate` for tiled multi-head GQA FlashAttention with optional causal mask.

    Accepts either 3D `[H, S, D]` or 4D `[B, H, S, D]` inputs and returns matching shape.
    """
    q_arr = np.asarray(q, dtype=np.float32)
    k_arr = np.asarray(k, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    if q_arr.ndim not in (3, 4) or k_arr.ndim != q_arr.ndim or v_arr.ndim != q_arr.ndim:
        raise ValueError(f"Expected 3D [H, S, D] or 4D [B, H, S, D], got q={q_arr.shape}")

    squeezed = q_arr.ndim == 3
    if squeezed:
        q_arr = q_arr[None, ...]
        k_arr = k_arr[None, ...]
        v_arr = v_arr[None, ...]

    bsz, h_q, s_q, head_dim = q_arr.shape
    _, h_kv, s_kv, _ = k_arr.shape
    validate_flash_attn_gqa_shapes(h_q, h_kv, head_dim, s_q, s_kv, kv_block_size=kv_block_size)

    kernel = get_flash_attn_gqa_nki_kernel(allocator_mode)
    if not is_nki_sdk_available() or kernel is None:
        raise RuntimeError(
            "AWS Neuron NKI SDK (`nki.simulate`) is not installed in this environment."
        )
    nki = importlib.import_module("nki")

    sm_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    sim_fn = nki.simulate(kernel)
    batch_outs: list[NDArray[np.float32]] = []
    for b in range(bsz):
        q_t = np.ascontiguousarray(np.transpose(q_arr[b], (0, 2, 1)))  # [H_q, D, S_q]
        k_t = np.ascontiguousarray(np.transpose(k_arr[b], (0, 2, 1)))  # [H_kv, D, S_kv]
        v_b = np.ascontiguousarray(v_arr[b])  # [H_kv, S_kv, D]
        out_b = sim_fn(
            q_t,
            k_t,
            v_b,
            sm_scale,
            causal=causal,
            kv_block_size=kv_block_size,
        )
        batch_outs.append(np.asarray(out_b, dtype=np.float32))

    stacked = np.stack(batch_outs, axis=0)
    return stacked[0] if squeezed else stacked


def simulate_flash_attn_single_head(
    q: NDArray[np.float32],
    k: NDArray[np.float32],
    v: NDArray[np.float32],
    *,
    causal: bool = False,
    kv_block_size: int = 64,
    scale: float | None = None,
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> NDArray[np.float32]:
    """Run real `nki.simulate` for a single-head `[S, D]` FlashAttention slice."""
    out = simulate_flash_attn_gqa(
        q[None, :, :],
        k[None, :, :],
        v[None, :, :],
        causal=causal,
        kv_block_size=kv_block_size,
        scale=scale,
        allocator_mode=allocator_mode,
    )
    return np.asarray(out[0], dtype=np.float32)
