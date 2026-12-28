# SPDX-License-Identifier: Apache-2.0
"""Bit-exact OCP Microscaling (MX) v1.0 FP4 E2M1 + E8M0 scale format and N-Pair pre-packing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

OCP_MXFP4_BLOCK_SIZE = 32
E2M1_EMAX = 2  # Largest power-of-two in FP4 E2M1 is 2^2 = 4.0 (max value is 6.0).
E8M0_EXPONENT_BIAS = 127
E8M0_NAN_CODE = 255

# Bit-exact OCP MX v1.0 FP4 E2M1 lookup table for all 16 4-bit unsigned codes (0..15).
# Bit 3 = sign, Bits 2..1 = exponent (bias 1), Bit 0 = mantissa. No Inf, no NaN.
E2M1_LUT16: NDArray[np.float32] = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float32,
)


@dataclass(frozen=True, slots=True)
class Lut256Tables:
    """Precomputed 256-entry LUTs for single-instruction GpSimd `nisa.nc_n_gather` dequantization."""

    lut_lo: NDArray[np.float32]
    lut_hi: NDArray[np.float32]
    lut_e8m0: NDArray[np.float32]
    lut_e8m0_fp64: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class MXFP4Tensor:
    """Packed OCP MXFP4 weight matrix with E8M0 shared block scales."""

    packed: NDArray[np.uint8]
    scales: NDArray[np.uint8]
    original_shape: tuple[int, int]
    block_size: int = OCP_MXFP4_BLOCK_SIZE
    scale_axis: Literal[0, 1] = 0
    pack_layout: Literal["npair", "adjacent"] = "npair"


def decode_e2m1_nibble(nibble: int) -> float:
    """Decode a single 4-bit E2M1 code (0..15) per OCP MX v1.0."""
    if not 0 <= nibble <= 15:
        raise ValueError(f"E2M1 nibble must be in [0, 15], got {nibble}")
    return float(E2M1_LUT16[nibble])


def decode_e8m0_scale(code: int) -> float:
    """Decode an 8-bit E8M0 shared scale code (0..254 -> 2^(u-127), 255 -> NaN)."""
    if not 0 <= code <= 255:
        raise ValueError(f"E8M0 code must be in [0, 255], got {code}")
    if code == E8M0_NAN_CODE:
        return float("nan")
    return float(np.ldexp(1.0, code - E8M0_EXPONENT_BIAS))


def build_lut256_tables() -> Lut256Tables:
    """Construct bit-exact LUT256_LO, LUT256_HI, and LUT256_E8M0 tables."""
    byte_vals = np.arange(256, dtype=np.uint16)
    lo_nibbles = (byte_vals & 0x0F).astype(np.intp)
    hi_nibbles = ((byte_vals >> 4) & 0x0F).astype(np.intp)

    lut_lo = E2M1_LUT16[lo_nibbles].copy()
    lut_hi = E2M1_LUT16[hi_nibbles].copy()

    lut_e8m0 = np.empty(256, dtype=np.float32)
    lut_e8m0_fp64 = np.empty(256, dtype=np.float64)
    exponents = np.arange(255, dtype=np.int32) - E8M0_EXPONENT_BIAS
    lut_e8m0[:255] = np.ldexp(np.ones(255, dtype=np.float32), exponents)
    lut_e8m0[E8M0_NAN_CODE] = np.float32(np.nan)
    lut_e8m0_fp64[:255] = np.ldexp(np.ones(255, dtype=np.float64), exponents)
    lut_e8m0_fp64[E8M0_NAN_CODE] = np.float64(np.nan)

    return Lut256Tables(
        lut_lo=lut_lo,
        lut_hi=lut_hi,
        lut_e8m0=lut_e8m0,
        lut_e8m0_fp64=lut_e8m0_fp64,
    )


def encode_e2m1_rne(values: NDArray[np.floating[Any]]) -> NDArray[np.uint8]:
    """Quantize floating-point values into 4-bit FP4 E2M1 codes using IEEE round-to-nearest-even."""
    arr = np.asarray(values, dtype=np.float64)
    sign_bit = np.signbit(arr).astype(np.uint8) << 3
    mag = np.abs(arr)

    # Exact IEEE RNE boundaries for {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    # Even codes (0, 2, 4, 6) absorb exact midpoint ties; odd codes (1, 3, 5) are strict intervals.
    code = np.zeros(arr.shape, dtype=np.uint8)
    code = np.where((mag > 0.25) & (mag < 0.75), np.uint8(1), code)
    code = np.where((mag >= 0.75) & (mag <= 1.25), np.uint8(2), code)
    code = np.where((mag > 1.25) & (mag < 1.75), np.uint8(3), code)
    code = np.where((mag >= 1.75) & (mag <= 2.5), np.uint8(4), code)
    code = np.where((mag > 2.5) & (mag < 3.5), np.uint8(5), code)
    code = np.where((mag >= 3.5) & (mag <= 5.0), np.uint8(6), code)
    code = np.where(mag > 5.0, np.uint8(7), code)
    # NaN inputs map to zero magnitude with preserved sign (scale E8M0=255 propagates NaN).
    code = np.where(np.isnan(arr), np.uint8(0), code)
    return (sign_bit | code).astype(np.uint8)


def pack_mxfp4_npair(nibbles: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Load-time N-Pair nibble pre-packing: W_packed[k, j] = lo(W[k, j]) | hi(W[k, j + N//2]).

    Eliminates runtime bit-interleaving inside SBUF: `nc_n_gather(LUT256_LO)` produces columns
    `0..N//2-1` and `nc_n_gather(LUT256_HI)` produces columns `N//2..N-1` contiguously.
    """
    arr = np.asarray(nibbles, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"pack_mxfp4_npair expects a 2D array [K, N], got shape {arr.shape}")
    k_dim, n_dim = arr.shape
    if n_dim % 2 != 0:
        raise ValueError(f"N dimension must be even for N-pair packing, got N={n_dim}")
    if np.any(arr > 15):
        raise ValueError("Nibble values must lie in [0, 15].")
    half_n = n_dim // 2
    lo = arr[:, :half_n] & np.uint8(0x0F)
    hi = (arr[:, half_n:] & np.uint8(0x0F)) << np.uint8(4)
    return np.ascontiguousarray((lo | hi).astype(np.uint8))


def unpack_mxfp4_npair(packed: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Inverse of `pack_mxfp4_npair`, restoring exact `[K, N]` 4-bit nibbles."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"unpack_mxfp4_npair expects a 2D array [K, N//2], got shape {arr.shape}")
    lo = arr & np.uint8(0x0F)
    hi = (arr >> np.uint8(4)) & np.uint8(0x0F)
    return np.ascontiguousarray(np.concatenate([lo, hi], axis=1).astype(np.uint8))


def pack_mxfp4_adjacent(nibbles: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Adjacent nibble packing: W_packed[k, j] = lo(W[k, 2j]) | hi(W[k, 2j+1])."""
    arr = np.asarray(nibbles, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] % 2 != 0:
        raise ValueError(f"pack_mxfp4_adjacent expects [K, even N], got shape {arr.shape}")
    if np.any(arr > 15):
        raise ValueError("Nibble values must lie in [0, 15].")
    lo = arr[:, 0::2] & np.uint8(0x0F)
    hi = (arr[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)
    return np.ascontiguousarray((lo | hi).astype(np.uint8))


def unpack_mxfp4_adjacent(packed: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Inverse of `pack_mxfp4_adjacent`, restoring `[K, N]` 4-bit nibbles."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"unpack_mxfp4_adjacent expects [K, N//2], got shape {arr.shape}")
    k_dim, half_n = arr.shape
    out = np.empty((k_dim, half_n * 2), dtype=np.uint8)
    out[:, 0::2] = arr & np.uint8(0x0F)
    out[:, 1::2] = (arr >> np.uint8(4)) & np.uint8(0x0F)
    return out


def _compute_e8m0_block_scales(
    blocks: NDArray[np.float64],
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Compute OCP MX v1.0 E8M0 shared scales along the last axis of `blocks`."""
    has_nan = np.any(np.isnan(blocks), axis=-1)
    has_inf = np.any(np.isinf(blocks), axis=-1)
    safe_abs = np.where(np.isfinite(blocks), np.abs(blocks), 0.0)
    amax = np.max(safe_abs, axis=-1)

    scale_codes = np.zeros(amax.shape, dtype=np.uint8)
    nonzero = (amax > 0.0) & (~has_nan) & (~has_inf)
    if np.any(nonzero):
        shared_exp = np.floor(np.log2(amax[nonzero])).astype(np.int32) - E2M1_EMAX
        biased = np.clip(shared_exp + E8M0_EXPONENT_BIAS, 0, 254).astype(np.uint8)
        scale_codes[nonzero] = biased
    # Per OCP MX v1.0, blocks containing NaN or Inf propagate NaN via E8M0=255.
    scale_codes = np.where(has_nan | has_inf, np.uint8(E8M0_NAN_CODE), scale_codes)

    scale_fp64 = np.empty(scale_codes.shape, dtype=np.float64)
    valid = scale_codes != E8M0_NAN_CODE
    scale_fp64[valid] = np.ldexp(
        np.ones(int(np.sum(valid)), dtype=np.float64),
        scale_codes[valid].astype(np.int32) - E8M0_EXPONENT_BIAS,
    )
    scale_fp64[~valid] = np.nan
    return scale_codes, scale_fp64


def quantize_to_mxfp4(
    weights: NDArray[np.floating[Any]],
    *,
    block_size: int = OCP_MXFP4_BLOCK_SIZE,
    scale_axis: Literal[0, 1] = 0,
    pack_layout: Literal["npair", "adjacent"] = "npair",
) -> MXFP4Tensor:
    """Quantize a 2D weight matrix `[K, N]` to bit-exact OCP MXFP4 with E8M0 block scales."""
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"quantize_to_mxfp4 expects 2D array [K, N], got shape {arr.shape}")
    k_dim, n_dim = arr.shape
    if n_dim % 2 != 0:
        raise ValueError(f"N dimension must be even for 4-bit packing, got N={n_dim}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    if scale_axis == 0:
        if k_dim % block_size != 0:
            raise ValueError(
                f"K={k_dim} must be divisible by block_size={block_size} when scale_axis=0"
            )
        num_blocks = k_dim // block_size
        # Move block elements to the last axis: [num_blocks, N, block_size]
        blocks = arr.reshape(num_blocks, block_size, n_dim).transpose(0, 2, 1)
        scale_codes, scale_fp64 = _compute_e8m0_block_scales(blocks)
        scaled = np.where(
            np.isnan(scale_fp64[..., None]),
            np.nan,
            blocks / scale_fp64[..., None],
        )
        nibbles = encode_e2m1_rne(scaled).transpose(0, 2, 1).reshape(k_dim, n_dim)
    else:
        if n_dim % block_size != 0:
            raise ValueError(
                f"N={n_dim} must be divisible by block_size={block_size} when scale_axis=1"
            )
        num_blocks = n_dim // block_size
        blocks = arr.reshape(k_dim, num_blocks, block_size)
        scale_codes, scale_fp64 = _compute_e8m0_block_scales(blocks)
        scaled = np.where(
            np.isnan(scale_fp64[..., None]),
            np.nan,
            blocks / scale_fp64[..., None],
        )
        nibbles = encode_e2m1_rne(scaled).reshape(k_dim, n_dim)

    packed = (
        pack_mxfp4_npair(nibbles) if pack_layout == "npair" else pack_mxfp4_adjacent(nibbles)
    )
    return MXFP4Tensor(
        packed=packed,
        scales=np.ascontiguousarray(scale_codes),
        original_shape=(k_dim, n_dim),
        block_size=block_size,
        scale_axis=scale_axis,
        pack_layout=pack_layout,
    )


def dequantize_mxfp4(
    packed: NDArray[np.uint8],
    scales: NDArray[np.uint8],
    *,
    block_size: int = OCP_MXFP4_BLOCK_SIZE,
    scale_axis: Literal[0, 1] = 0,
    pack_layout: Literal["npair", "adjacent"] = "npair",
    lut_tables: Lut256Tables | None = None,
    out_dtype: Literal["fp32", "fp64"] = "fp32",
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Dequantize packed OCP MXFP4 weights + E8M0 scales using LUT256 decoding."""
    tables = lut_tables if lut_tables is not None else build_lut256_tables()
    packed_u8 = np.asarray(packed, dtype=np.uint8)
    scales_u8 = np.asarray(scales, dtype=np.uint8)
    if packed_u8.ndim != 2:
        raise ValueError(f"packed must be 2D [K, N//2], got {packed_u8.shape}")

    k_dim, half_n = packed_u8.shape
    n_dim = half_n * 2

    if pack_layout == "npair":
        lo_vals = tables.lut_lo[packed_u8]
        hi_vals = tables.lut_hi[packed_u8]
        mantissas = np.concatenate([lo_vals, hi_vals], axis=1)
    else:
        mantissas = np.empty((k_dim, n_dim), dtype=np.float32)
        mantissas[:, 0::2] = tables.lut_lo[packed_u8]
        mantissas[:, 1::2] = tables.lut_hi[packed_u8]

    if scale_axis == 0:
        expected_shape = (k_dim // block_size, n_dim)
        if scales_u8.shape != expected_shape:
            raise ValueError(
                f"Expected scales shape {expected_shape} for scale_axis=0, got {scales_u8.shape}"
            )
        repeat_axis = 0
    else:
        expected_shape = (k_dim, n_dim // block_size)
        if scales_u8.shape != expected_shape:
            raise ValueError(
                f"Expected scales shape {expected_shape} for scale_axis=1, got {scales_u8.shape}"
            )
        repeat_axis = 1

    if out_dtype == "fp64":
        expanded_f64: NDArray[np.float64] = np.repeat(
            tables.lut_e8m0_fp64[scales_u8], block_size, axis=repeat_axis
        )
        return np.asarray(mantissas.astype(np.float64) * expanded_f64, dtype=np.float64)

    expanded_f32: NDArray[np.float32] = np.repeat(
        tables.lut_e8m0[scales_u8], block_size, axis=repeat_axis
    )
    return np.asarray(mantissas * expanded_f32, dtype=np.float32)
