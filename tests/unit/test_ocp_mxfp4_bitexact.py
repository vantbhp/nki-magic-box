# SPDX-License-Identifier: Apache-2.0
"""Exhaustive OCP MX v1.0 bit-exact tests (16 E2M1 nibbles x 256 byte pairs x 256 E8M0 scales)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nki_box.kernels.mxfp4 import (
    E2M1_LUT16,
    E8M0_NAN_CODE,
    build_lut256_tables,
    decode_e2m1_nibble,
    decode_e8m0_scale,
    dequantize_mxfp4,
    dequantize_mxfp4_scalar_alu,
    encode_e2m1_rne,
    pack_mxfp4_adjacent,
    pack_mxfp4_npair,
    quantize_to_mxfp4,
    sbuf_budget_report,
    unpack_mxfp4_adjacent,
    unpack_mxfp4_npair,
)
from nki_box.runtime.weight_packer import (
    reconstruct_dequantized_from_tp_shards,
    repack_adjacent_mxfp4_for_tp,
    shard_and_pack_mxfp4_for_tp,
)

EXPECTED_E2M1_ALL_16: tuple[float, ...] = (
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
)


def test_all_16_e2m1_nibbles_bitexact() -> None:
    """Verify every 4-bit FP4 E2M1 code (0..15) including IEEE sign bit on -0.0."""
    for code, expected in enumerate(EXPECTED_E2M1_ALL_16):
        val = decode_e2m1_nibble(code)
        assert val == expected
        assert math.copysign(1.0, val) == math.copysign(1.0, expected)
        assert float(E2M1_LUT16[code]) == expected
        assert math.copysign(1.0, float(E2M1_LUT16[code])) == math.copysign(1.0, expected)

    # Round-trip encode -> decode of every exact representable E2M1 value
    encoded = encode_e2m1_rne(E2M1_LUT16)
    assert np.array_equal(encoded, np.arange(16, dtype=np.uint8))


def test_e2m1_rne_midpoint_ties_and_saturation() -> None:
    """Verify IEEE round-to-nearest-ties-to-even at every midpoint and saturation above 6.0."""
    test_inputs = np.array(
        [
            0.25,   # tie(0.0, 0.5) -> even 0 (0.0)
            0.251,  # -> 0.5
            0.75,   # tie(0.5, 1.0) -> even 2 (1.0)
            1.25,   # tie(1.0, 1.5) -> even 2 (1.0)
            1.251,  # -> 1.5
            1.75,   # tie(1.5, 2.0) -> even 4 (2.0)
            2.5,    # tie(2.0, 3.0) -> even 4 (2.0)
            2.501,  # -> 3.0
            3.5,    # tie(3.0, 4.0) -> even 6 (4.0)
            5.0,    # tie(4.0, 6.0) -> even 6 (4.0)
            5.001,  # -> 6.0
            100.0,  # saturate -> 6.0 (no Inf in E2M1)
            -5.0,   # tie(-4.0, -6.0) -> even -4.0
            -100.0, # saturate -> -6.0
        ],
        dtype=np.float32,
    )
    expected_vals = np.array(
        [0.0, 0.5, 1.0, 1.0, 1.5, 2.0, 2.0, 3.0, 4.0, 4.0, 6.0, 6.0, -4.0, -6.0],
        dtype=np.float32,
    )
    decoded = E2M1_LUT16[encode_e2m1_rne(test_inputs)]
    assert np.array_equal(decoded, expected_vals)


def test_all_256_byte_pairs_lut256_lo_and_hi() -> None:
    """Exhaustively test all 256 packed uint8 byte pairs across LUT256_LO and LUT256_HI."""
    tables = build_lut256_tables()
    assert tables.lut_lo.shape == (256,)
    assert tables.lut_hi.shape == (256,)
    for byte_val in range(256):
        lo_code = byte_val & 0x0F
        hi_code = (byte_val >> 4) & 0x0F
        expected_lo = EXPECTED_E2M1_ALL_16[lo_code]
        expected_hi = EXPECTED_E2M1_ALL_16[hi_code]
        assert float(tables.lut_lo[byte_val]) == expected_lo
        assert float(tables.lut_hi[byte_val]) == expected_hi
        assert math.copysign(1.0, float(tables.lut_lo[byte_val])) == math.copysign(1.0, expected_lo)
        assert math.copysign(1.0, float(tables.lut_hi[byte_val])) == math.copysign(1.0, expected_hi)


def test_all_256_e8m0_scales_and_nan() -> None:
    """Exhaustively test all 256 E8M0 scale codes: 0..254 == 2^(u-127), 255 == NaN."""
    tables = build_lut256_tables()
    assert tables.lut_e8m0.shape == (256,)
    for u in range(255):
        expected_fp64 = math.ldexp(1.0, u - 127)
        assert decode_e8m0_scale(u) == expected_fp64
        assert float(tables.lut_e8m0_fp64[u]) == expected_fp64
        expected_fp32 = float(np.ldexp(np.float32(1.0), u - 127))
        assert float(tables.lut_e8m0[u]) == expected_fp32
        assert np.isfinite(tables.lut_e8m0[u])

    assert math.isnan(decode_e8m0_scale(E8M0_NAN_CODE))
    assert np.isnan(tables.lut_e8m0[E8M0_NAN_CODE])
    assert np.isnan(tables.lut_e8m0_fp64[E8M0_NAN_CODE])


def test_npair_and_adjacent_packer_roundtrip_exhaustive() -> None:
    """Verify Load-time N-Pair nibble pre-packing W_packed[k, j] = (W[k, j], W[k, j+N//2])."""
    rng = np.random.default_rng(2026)
    nibbles = rng.integers(0, 16, size=(64, 128), dtype=np.uint8)

    packed_npair = pack_mxfp4_npair(nibbles)
    assert packed_npair.shape == (64, 64)
    # Directly verify N-pair bit invariant for every element
    for k in (0, 17, 63):
        for j in (0, 1, 31, 63):
            expected_byte = (int(nibbles[k, j]) & 0x0F) | ((int(nibbles[k, j + 64]) & 0x0F) << 4)
            assert int(packed_npair[k, j]) == expected_byte

    unpacked_npair = unpack_mxfp4_npair(packed_npair)
    assert np.array_equal(unpacked_npair, nibbles)

    packed_adj = pack_mxfp4_adjacent(nibbles)
    assert np.array_equal(unpack_mxfp4_adjacent(packed_adj), nibbles)


def test_mxfp4_quantize_dequantize_exact_and_scalar_alu_parity() -> None:
    """Verify exact round-trip for representable blocks, NaN propagation, and LUT256 == scalar ALU."""
    rng = np.random.default_rng(7)
    # Construct blocks with exact powers-of-two scales and E2M1 mantissas
    k_dim, n_dim = 128, 64
    nibbles = rng.integers(0, 16, size=(k_dim, n_dim), dtype=np.uint8)
    # Ensure each block of 32 has at least one magnitude 6.0 so OCP floor scale is uniquely determined
    nibbles[0::32, :] = 7
    block_exps = rng.integers(-8, 9, size=(k_dim // 32, n_dim), dtype=np.int32)
    scales_f64 = np.ldexp(np.ones_like(block_exps, dtype=np.float64), block_exps)
    exact_weights = E2M1_LUT16[nibbles].astype(np.float64) * np.repeat(scales_f64, 32, axis=0)

    mx = quantize_to_mxfp4(exact_weights, block_size=32, scale_axis=0, pack_layout="npair")
    deq_lut = dequantize_mxfp4(
        mx.packed, mx.scales, block_size=32, scale_axis=0, pack_layout="npair", out_dtype="fp32"
    )
    deq_alu = dequantize_mxfp4_scalar_alu(
        mx.packed, mx.scales, block_size=32, pack_layout="npair"
    )
    assert np.array_equal(deq_lut, exact_weights.astype(np.float32))
    assert np.array_equal(deq_lut, deq_alu)

    # Verify NaN in a block propagates via E8M0=255
    weights_nan = exact_weights.copy()
    weights_nan[5, 3] = np.nan
    mx_nan = quantize_to_mxfp4(weights_nan, block_size=32, scale_axis=0, pack_layout="npair")
    assert int(mx_nan.scales[0, 3]) == E8M0_NAN_CODE
    deq_nan = dequantize_mxfp4(mx_nan.packed, mx_nan.scales, block_size=32, pack_layout="npair")
    assert np.all(np.isnan(deq_nan[:32, 3]))
    assert np.all(np.isfinite(deq_nan[32:, 3]))


def test_tp_weight_packer_col_and_row_sharding_roundtrip() -> None:
    """Verify N-Pair MXFP4 load-time TP sharding & adjacent checkpoint repacking."""
    rng = np.random.default_rng(99)
    weights = rng.normal(0.0, 0.5, size=(128, 256)).astype(np.float32)

    col_shards = shard_and_pack_mxfp4_for_tp(weights, tp_degree=8, shard_dim="col")
    assert len(col_shards) == 8
    assert all(s.local_shape == (128, 32) and s.packed_npair.shape == (128, 16) for s in col_shards)
    reconstructed_col = reconstruct_dequantized_from_tp_shards(col_shards)
    full_mx = quantize_to_mxfp4(weights, block_size=32, scale_axis=0, pack_layout="npair")
    full_deq = dequantize_mxfp4(full_mx.packed, full_mx.scales, block_size=32, pack_layout="npair")
    assert np.array_equal(reconstructed_col, full_deq)

    row_shards = shard_and_pack_mxfp4_for_tp(weights, tp_degree=4, shard_dim="row")
    assert len(row_shards) == 4
    assert all(s.local_shape == (32, 256) and s.packed_npair.shape == (32, 128) for s in row_shards)
    reconstructed_row = reconstruct_dequantized_from_tp_shards(row_shards)
    assert np.array_equal(reconstructed_row, full_deq)

    # Lossless adjacent-packed -> N-Pair TP repacking
    adj_mx = quantize_to_mxfp4(weights, block_size=32, scale_axis=0, pack_layout="adjacent")
    repacked_col = repack_adjacent_mxfp4_for_tp(
        adj_mx.packed, adj_mx.scales, tp_degree=8, shard_dim="col"
    )
    assert np.array_equal(reconstruct_dequantized_from_tp_shards(repacked_col), full_deq)


def test_sbuf_and_psum_deterministic_byte_budget() -> None:
    """Verify exact Trainium2 fused MXFP4 MoE GEMM budget: 4.625 MiB / 28 MiB SBUF, 1.0 / 2.0 MiB PSUM."""
    report = sbuf_budget_report()
    assert report.sbuf_bytes == 4_849_664
    assert report.sbuf_mib == pytest.approx(4.625, abs=1e-12)
    assert report.sbuf_capacity_mib == pytest.approx(28.0, abs=1e-12)
    assert report.psum_bytes == 1_048_576
    assert report.psum_mib == pytest.approx(1.0, abs=1e-12)
    assert report.psum_capacity_mib == pytest.approx(2.0, abs=1e-12)
    assert report.fits_sbuf is True
    assert report.fits_psum is True
    assert report.fits_hardware is True

    # Oversized N-tile cleanly triggers SBUF & PSUM OOM detection
    oom_report = sbuf_budget_report(n_tile=16384)
    assert oom_report.fits_sbuf is False
    assert oom_report.fits_psum is False
    assert oom_report.fits_hardware is False
