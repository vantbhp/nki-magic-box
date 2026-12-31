# SPDX-License-Identifier: Apache-2.0
"""Trainium2 (NeuronCore-v3) Fused MXFP4 MoE GEMM NKI kernel, SBUF budgeter, and golden oracle."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from nki_box.contracts.hardware import SiliconGen
from nki_box.contracts.kernel import AllocatorMode, DequantMode
from nki_box.kernels.dispatch import build_compile_config, is_nki_sdk_available
from nki_box.kernels.mxfp4.format_ocp import (
    OCP_MXFP4_BLOCK_SIZE,
    Lut256Tables,
    build_lut256_tables,
    dequantize_mxfp4,
)

PNC_SBUF_CAPACITY_BYTES = 28 * 1024 * 1024  # 28.0 MiB per Physical NeuronCore-v3
PNC_PSUM_CAPACITY_BYTES = 2 * 1024 * 1024  # 2.0 MiB per Physical NeuronCore-v3
SBUF_PARTITIONS = 128
GPSIMD_GATHER_CHUNK = 512
# Max finite magnitude shared bit-identically by Trainium2 float8_e4m3 and OCP float8_e4m3fn.
TRN2_FP8_E4M3_MAX = 240.0


def validate_trn2_mxfp4_gemm_shapes(
    m_dim: int,
    k_dim: int,
    half_n: int,
    *,
    use_fp8_double_row: bool = False,
) -> tuple[int, int, int, int]:
    """Validate `(M, K, N//2)` tile divisibility so trailing elements are never silently truncated."""
    if m_dim <= 0 or m_dim > SBUF_PARTITIONS:
        raise ValueError(f"m_dim must be in [1, {SBUF_PARTITIONS}], got {m_dim}")
    if k_dim <= 0 or half_n <= 0:
        raise ValueError(f"k_dim and half_n must be positive, got k_dim={k_dim}, half_n={half_n}")
    n_half_tile = min(half_n, 256)
    if half_n % n_half_tile != 0:
        raise ValueError(
            f"half_n ({half_n}) must be divisible by n_half_tile ({n_half_tile}) "
            "to prevent silent column truncation."
        )
    num_n_tiles = half_n // n_half_tile

    if use_fp8_double_row:
        if k_dim % 2 != 0:
            raise ValueError(f"FP8 double_row mode requires even K dimension, got K={k_dim}")
        k_pairs_total = k_dim // 2
        p_tile = min(k_pairs_total, SBUF_PARTITIONS)
        if k_pairs_total % p_tile != 0:
            raise ValueError(
                f"K//2 ({k_pairs_total}) must be divisible by p_tile ({p_tile}) "
                "to prevent silent K-tile truncation."
            )
        num_k_tiles = k_pairs_total // p_tile
    else:
        p_tile = min(k_dim, SBUF_PARTITIONS)
        if k_dim % p_tile != 0:
            raise ValueError(
                f"K ({k_dim}) must be divisible by p_tile ({p_tile}) "
                "to prevent silent K-tile truncation."
            )
        num_k_tiles = k_dim // p_tile
    return p_tile, num_k_tiles, n_half_tile, num_n_tiles


@dataclass(frozen=True, slots=True)
class BufferFootprint:
    """Single SBUF or PSUM tensor allocation entry."""

    name: str
    memory: Literal["sbuf", "psum"]
    shape: tuple[int, ...]
    dtype_bytes: int
    slots: int

    @property
    def total_bytes(self) -> int:
        elems = 1
        for dim in self.shape:
            elems *= dim
        return elems * self.dtype_bytes * self.slots


@dataclass(frozen=True, slots=True)
class SbufBudgetReport:
    """Deterministic SBUF & PSUM memory budget report for Trainium2 fused MXFP4 MoE GEMM."""

    m_tile: int
    k_tile: int
    n_tile: int
    pingpong_slots: int
    compute_dtype: Literal["fp8", "bf16"]
    sbuf_bytes: int
    sbuf_capacity_bytes: int
    psum_bytes: int
    psum_capacity_bytes: int
    buffers: tuple[BufferFootprint, ...]

    @property
    def sbuf_mib(self) -> float:
        return self.sbuf_bytes / (1024.0 * 1024.0)

    @property
    def sbuf_capacity_mib(self) -> float:
        return self.sbuf_capacity_bytes / (1024.0 * 1024.0)

    @property
    def psum_mib(self) -> float:
        return self.psum_bytes / (1024.0 * 1024.0)

    @property
    def psum_capacity_mib(self) -> float:
        return self.psum_capacity_bytes / (1024.0 * 1024.0)

    @property
    def fits_sbuf(self) -> bool:
        return self.sbuf_bytes <= self.sbuf_capacity_bytes

    @property
    def fits_psum(self) -> bool:
        return self.psum_bytes <= self.psum_capacity_bytes

    @property
    def fits_hardware(self) -> bool:
        return self.fits_sbuf and self.fits_psum


def sbuf_budget_report(
    *,
    m_tile: int = 128,
    k_tile: int = 128,
    n_tile: int = 1024,
    k_prefetch_tiles: int = 8,
    pingpong_slots: int = 2,
    compute_dtype: Literal["fp8", "bf16"] = "fp8",
    sbuf_capacity_bytes: int = PNC_SBUF_CAPACITY_BYTES,
    psum_capacity_bytes: int = PNC_PSUM_CAPACITY_BYTES,
) -> SbufBudgetReport:
    """Compute exact SBUF/PSUM byte allocations for 2-slot ping-pong fused MXFP4 MoE GEMM.

    For the canonical Trainium2 fused SwiGLU MoE schedule
    (`m_tile=128, k_tile=128, n_tile=1024, k_prefetch_tiles=8, pingpong_slots=2`),
    the exact footprint is:
      - SBUF: 4,849,664 bytes = 4.625 MiB / 28.0 MiB (16.52% utilization)
      - PSUM: 1,048,576 bytes = 1.000 MiB / 2.0 MiB (50.00% utilization)
    """
    if m_tile <= 0 or k_tile <= 0 or n_tile <= 0 or pingpong_slots <= 0:
        raise ValueError("Tile dimensions and pingpong_slots must be positive integers.")
    if n_tile % 2 != 0:
        raise ValueError(f"n_tile must be even for N-pair nibble packing, got {n_tile}")

    k_window = k_tile * k_prefetch_tiles
    half_n = n_tile // 2
    scale_cols = max(1, n_tile // 4)

    buffers = (
        # Replicated 256-entry LUT tables across 128 SBUF partitions for GpSimd nc_n_gather
        BufferFootprint("lut256_lo", "sbuf", (SBUF_PARTITIONS, 256), 2, 1),
        BufferFootprint("lut256_hi", "sbuf", (SBUF_PARTITIONS, 256), 2, 1),
        BufferFootprint("lut256_e8m0", "sbuf", (SBUF_PARTITIONS, 256), 4, 1),
        # 2-slot ping-pong activation staging in SBUF
        BufferFootprint("act_x_pingpong", "sbuf", (m_tile, k_window), 2, pingpong_slots),
        # 2-slot ping-pong packed MXFP4 weights for gate + up projections (N-pair packed)
        BufferFootprint(
            "w_packed_pingpong", "sbuf", (2, k_tile, half_n), 1, pingpong_slots
        ),
        # 2-slot ping-pong E8M0 block scale staging for gate + up projections
        BufferFootprint(
            "w_scales_pingpong", "sbuf", (2, k_tile, scale_cols), 1, pingpong_slots
        ),
        # 2-slot ping-pong dequantized weight tiles staged for TensorE (BF16 / FP8-pair)
        BufferFootprint(
            "dequant_w_pingpong", "sbuf", (2, k_tile, n_tile), 2, pingpong_slots
        ),
        # 2-slot ping-pong scale multiplication scratch in FP32
        BufferFootprint(
            "dequant_scale_scratch", "sbuf", (k_tile, n_tile), 4, pingpong_slots
        ),
        # SwiGLU intermediate buffers (gate_out + up_out) in SBUF
        BufferFootprint("swiglu_intermediate_sbuf", "sbuf", (2, m_tile, n_tile), 4, 1),
        # Final FP32 output accumulator tile in SBUF prior to HBM DMA store
        BufferFootprint("output_accum_sbuf", "sbuf", (m_tile, n_tile), 4, 1),
        # PSUM accumulators: 2 banks for gate_proj + 2 banks for up_proj = 1.0 MiB / 2.0 MiB
        BufferFootprint("gate_psum", "psum", (m_tile, n_tile), 4, 1),
        BufferFootprint("up_psum", "psum", (m_tile, n_tile), 4, 1),
    )

    sbuf_bytes = sum(b.total_bytes for b in buffers if b.memory == "sbuf")
    psum_bytes = sum(b.total_bytes for b in buffers if b.memory == "psum")
    return SbufBudgetReport(
        m_tile=m_tile,
        k_tile=k_tile,
        n_tile=n_tile,
        pingpong_slots=pingpong_slots,
        compute_dtype=compute_dtype,
        sbuf_bytes=sbuf_bytes,
        sbuf_capacity_bytes=sbuf_capacity_bytes,
        psum_bytes=psum_bytes,
        psum_capacity_bytes=psum_capacity_bytes,
        buffers=buffers,
    )


def _round_bf16(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    """IEEE round-to-nearest-even FP32 -> BF16 -> FP32 simulation."""
    bits = arr.view(np.uint32).astype(np.uint32, copy=True)
    # Handle NaN preservation while applying RNE rounding on finite numbers
    is_nan = np.isnan(arr)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    rounded = np.where(is_nan, bits | np.uint32(0x00400000), rounded)
    return rounded.astype(np.uint32).view(np.float32)


def _round_fp8_e4m3fn(arr: NDArray[np.float32]) -> NDArray[np.float32]:
    """Software OCP FP8 E4M3FN round-to-nearest-even quantization -> FP32 dequantization.

    OCP FP8 E4M3FN: 1 sign, 4 exponent (bias=7), 3 mantissa, max finite value = 448.0, no Inf.
    """
    x = np.asarray(arr, dtype=np.float64)
    sign = np.where(np.signbit(x), -1.0, 1.0)
    mag = np.abs(x)
    out = np.zeros_like(x, dtype=np.float64)

    is_nan = np.isnan(x)
    # Saturate values exceeding max finite E4M3FN (448.0)
    clipped = np.minimum(mag, 448.0)

    # Subnormal range: < 2^-6 = 0.015625, quantum = 2^-9
    sub_mask = (~is_nan) & (clipped < 2.0**-6)
    if np.any(sub_mask):
        sub_step = 2.0**-9
        out[sub_mask] = np.rint(clipped[sub_mask] / sub_step) * sub_step

    # Normal range: [2^-6, 448.0], 3 mantissa bits -> step = 2^(exp - 3)
    norm_mask = (~is_nan) & (~sub_mask) & (clipped > 0.0)
    if np.any(norm_mask):
        vals = clipped[norm_mask]
        exp = np.floor(np.log2(vals))
        norm_step = np.ldexp(np.ones_like(exp), exp.astype(np.int32) - 3)
        q = np.rint(vals / norm_step) * norm_step
        out[norm_mask] = np.minimum(q, 448.0)

    out = sign * out
    out = np.where(is_nan, np.nan, out)
    return out.astype(np.float32)


def _decode_e2m1_scalar_alu_u32(nibbles: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Bit-exact scalar ALU E2M1 decoding using shift/mask arithmetic (no LUT gather)."""
    n = nibbles.astype(np.uint32)
    sign_bit = (n >> np.uint32(3)) & np.uint32(1)
    exp = (n >> np.uint32(1)) & np.uint32(3)
    mant = n & np.uint32(1)

    # Subnormal (exp == 0): 0.0 if mant == 0 else 0.5
    # Normal (exp >= 1): 2^(exp - 1) * (1.0 + 0.5 * mant)
    sub_val = mant.astype(np.float32) * np.float32(0.5)
    norm_scale = np.ldexp(np.ones(n.shape, dtype=np.float32), exp.astype(np.int32) - 1)
    norm_val = norm_scale * (np.float32(1.0) + np.float32(0.5) * mant.astype(np.float32))
    mag = np.where(exp == 0, sub_val, norm_val)

    # Preserve IEEE -0.0 sign bit when sign_bit == 1
    mag_bits = mag.view(np.uint32)
    signed_bits = mag_bits | (sign_bit << np.uint32(31))
    return signed_bits.astype(np.uint32).view(np.float32)


def dequantize_mxfp4_scalar_alu(
    packed: NDArray[np.uint8],
    scales: NDArray[np.uint8],
    *,
    block_size: int = OCP_MXFP4_BLOCK_SIZE,
    pack_layout: Literal["npair", "adjacent"] = "npair",
) -> NDArray[np.float32]:
    """Reference dequantization matching `DequantMode.SCALAR_ALU_U32` bit-for-bit."""
    packed_u8 = np.asarray(packed, dtype=np.uint8)
    scales_u8 = np.asarray(scales, dtype=np.uint8)
    k_dim, half_n = packed_u8.shape
    n_dim = half_n * 2

    lo_nib = packed_u8 & np.uint8(0x0F)
    hi_nib = (packed_u8 >> np.uint8(4)) & np.uint8(0x0F)
    lo_f32 = _decode_e2m1_scalar_alu_u32(lo_nib)
    hi_f32 = _decode_e2m1_scalar_alu_u32(hi_nib)

    if pack_layout == "npair":
        mantissas = np.concatenate([lo_f32, hi_f32], axis=1)
    else:
        mantissas = np.empty((k_dim, n_dim), dtype=np.float32)
        mantissas[:, 0::2] = lo_f32
        mantissas[:, 1::2] = hi_f32

    # Decode E8M0 using IEEE float32 exponent bit synthesis
    decoded_scales = np.empty(scales_u8.shape, dtype=np.float32)
    valid = scales_u8 != 255
    decoded_scales[valid] = np.ldexp(
        np.ones(int(np.sum(valid)), dtype=np.float32),
        scales_u8[valid].astype(np.int32) - 127,
    )
    decoded_scales[~valid] = np.float32(np.nan)
    expanded_scales = np.repeat(decoded_scales, block_size, axis=0)
    return np.asarray(mantissas * expanded_scales, dtype=np.float32)


def reference_mxfp4_moe_gemm(
    x: NDArray[np.floating[Any]],
    w_packed: NDArray[np.uint8],
    w_scales: NDArray[np.uint8],
    *,
    block_size: int = OCP_MXFP4_BLOCK_SIZE,
    pack_layout: Literal["npair", "adjacent"] = "npair",
    compute_dtype: Literal["fp8", "bf16", "fp32"] = "bf16",
    dequant_mode: DequantMode = DequantMode.LUT256_GATHER,
    lut_tables: Lut256Tables | None = None,
) -> NDArray[np.float32]:
    """Bit-exact NumPy golden oracle for Trainium2 fused MXFP4 MoE GEMM `Y = X @ W`."""
    x_f32 = np.asarray(x, dtype=np.float32)
    if x_f32.ndim != 2:
        raise ValueError(f"Expected 2D activation tensor [M, K], got shape {x_f32.shape}")

    if dequant_mode == DequantMode.LUT256_GATHER:
        w_dequant = np.asarray(
            dequantize_mxfp4(
                w_packed,
                w_scales,
                block_size=block_size,
                scale_axis=0,
                pack_layout=pack_layout,
                lut_tables=lut_tables,
                out_dtype="fp32",
            ),
            dtype=np.float32,
        )
    else:
        w_dequant = dequantize_mxfp4_scalar_alu(
            w_packed,
            w_scales,
            block_size=block_size,
            pack_layout=pack_layout,
        )

    if x_f32.shape[1] != w_dequant.shape[0]:
        raise ValueError(
            f"Inner K mismatch: X has shape {x_f32.shape}, W has shape {w_dequant.shape}"
        )

    if compute_dtype == "fp8":
        # Per-tensor dynamic FP8 scaling into [-240.0, 240.0] (bit-exact across trn2 float8_e4m3 & e4m3fn)
        x_amax = float(np.max(np.abs(x_f32))) if x_f32.size else 0.0
        w_amax = float(np.max(np.abs(w_dequant))) if w_dequant.size else 0.0
        x_scale = max(x_amax / TRN2_FP8_E4M3_MAX, 1e-12)
        w_scale = max(w_amax / TRN2_FP8_E4M3_MAX, 1e-12)
        x_q = _round_fp8_e4m3fn((x_f32 / np.float32(x_scale)).astype(np.float32))
        w_q = _round_fp8_e4m3fn((w_dequant / np.float32(w_scale)).astype(np.float32))
        acc = (x_q.astype(np.float64) @ w_q.astype(np.float64)) * (x_scale * w_scale)
        return np.asarray(acc, dtype=np.float32)

    if compute_dtype == "bf16":
        x_q = _round_bf16(x_f32)
        w_q = _round_bf16(w_dequant)
        return np.asarray(x_q.astype(np.float64) @ w_q.astype(np.float64), dtype=np.float32)

    return np.asarray(x_f32.astype(np.float64) @ w_dequant.astype(np.float64), dtype=np.float32)


def _silu(x: NDArray[np.float32]) -> NDArray[np.float32]:
    x64 = x.astype(np.float64)
    return np.asarray(x64 / (1.0 + np.exp(-x64)), dtype=np.float32)


def reference_mxfp4_swiglu_expert(
    x: NDArray[np.floating[Any]],
    w_gate_packed: NDArray[np.uint8],
    w_gate_scales: NDArray[np.uint8],
    w_up_packed: NDArray[np.uint8],
    w_up_scales: NDArray[np.uint8],
    w_down_packed: NDArray[np.uint8],
    w_down_scales: NDArray[np.uint8],
    *,
    block_size: int = OCP_MXFP4_BLOCK_SIZE,
    pack_layout: Literal["npair", "adjacent"] = "npair",
    compute_dtype: Literal["fp8", "bf16", "fp32"] = "bf16",
    dequant_mode: DequantMode = DequantMode.LUT256_GATHER,
) -> NDArray[np.float32]:
    """Golden oracle for fused MoE SwiGLU expert: `down(silu(gate(x)) * up(x))`."""
    tables = build_lut256_tables()
    gate = reference_mxfp4_moe_gemm(
        x,
        w_gate_packed,
        w_gate_scales,
        block_size=block_size,
        pack_layout=pack_layout,
        compute_dtype=compute_dtype,
        dequant_mode=dequant_mode,
        lut_tables=tables,
    )
    up = reference_mxfp4_moe_gemm(
        x,
        w_up_packed,
        w_up_scales,
        block_size=block_size,
        pack_layout=pack_layout,
        compute_dtype=compute_dtype,
        dequant_mode=dequant_mode,
        lut_tables=tables,
    )
    hidden = (_silu(gate) * up).astype(np.float32)
    return reference_mxfp4_moe_gemm(
        hidden,
        w_down_packed,
        w_down_scales,
        block_size=block_size,
        pack_layout=pack_layout,
        compute_dtype=compute_dtype,
        dequant_mode=dequant_mode,
        lut_tables=tables,
    )


_TRN2_MXFP4_KERNEL_CACHE: dict[AllocatorMode, Any] = {}


def _decode_e2m1_u32_sbuf(
    nisa: Any,
    nl: Any,
    nib_u32: Any,
    tile_shape: tuple[int, ...],
) -> Any:
    """Bit-exact Vector-Engine `uint32` E2M1 nibble decode inside SBUF (no LUT / no `nc_n_gather`).

    Decodes 4-bit OCP MX v1.0 E2M1 codes (`0..15`) to IEEE-754 float32:
      - `mag == 0, 1`: `sub_f32 = float32(mag) * 0.5` -> `{0.0, 0.5}`
      - `mag in 2..7`: `((mag + 252) << 22).view(float32)` -> `{1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`
      - Sign bit `(n & 8) << 28` OR-ed in `uint32` space to preserve IEEE `-0.0`.
    """
    mag_u32 = nl.ndarray(tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=mag_u32,
        data=nib_u32,
        op0=nl.bitwise_and,
        operand0=7,
        engine=nisa.engine.vector,
    )

    sign_bit_u32 = nl.ndarray(tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=sign_bit_u32,
        data=nib_u32,
        op0=nl.bitwise_and,
        operand0=8,
        op1=nl.left_shift,
        operand1=28,
        engine=nisa.engine.vector,
    )

    # Non-zero iff mag >= 2 (normal E2M1 codes); 0 iff mag in {0, 1} (subnormal/zero).
    is_norm_u32 = nl.ndarray(tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=is_norm_u32,
        data=mag_u32,
        op0=nl.right_shift,
        operand0=1,
        engine=nisa.engine.vector,
    )

    mag_f32 = nl.ndarray(tile_shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=mag_f32, src=mag_u32)

    out_f32 = nl.ndarray(tile_shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=out_f32, data=mag_f32, op0=nl.multiply, operand0=0.5)

    biased_u32 = nl.ndarray(tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=biased_u32, data=mag_f32, op0=nl.add, operand0=252.0)

    norm_bits_u32 = nl.ndarray(tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=norm_bits_u32,
        data=biased_u32,
        op0=nl.left_shift,
        operand0=22,
        engine=nisa.engine.vector,
    )
    nisa.tensor_copy_predicated(
        dst=out_f32,
        src=norm_bits_u32.view(nl.float32),
        predicate=is_norm_u32,
    )

    signed_bits_u32 = nl.ndarray(tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=signed_bits_u32,
        data1=out_f32.view(nl.uint32),
        data2=sign_bit_u32,
        op=nl.bitwise_or,
        engine=nisa.engine.vector,
    )

    decoded_f32 = nl.ndarray(tile_shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=decoded_f32, src=signed_bits_u32.view(nl.float32))
    return decoded_f32


def _define_trn2_mxfp4_nki_kernel(
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> Any:
    """Construct `@nki.jit(compile_config=...)` Trainium2 MXFP4 GEMM kernel bound to `CompileConfig`."""
    if not is_nki_sdk_available():
        return None

    nki = importlib.import_module("nki")
    nisa = importlib.import_module("nki.isa")
    nl = importlib.import_module("nki.language")
    compile_cfg = build_compile_config(allocator_mode, target=SiliconGen.TRN2)

    def _trn2_mxfp4_fused_gemm_kernel(
        x_t_hbm: Any,
        w_packed_hbm: Any,
        scale_lo_hbm: Any,
        scale_hi_hbm: Any,
        lut_lo_hbm: Any,
        lut_hi_hbm: Any,
        lut_e8m0_hbm: Any,
        use_fp8_double_row: bool = False,
        use_scalar_alu_dequant: bool = False,
        fp8_x_scale: float = 1.0,
        fp8_w_scale: float = 1.0,
    ) -> Any:
        """3-engine overlapped MXFP4 GEMM on NeuronCore-v3 (DMA || Dequant || TensorE).

        Supports:
          - `use_scalar_alu_dequant=False` (`DequantMode.LUT256_GATHER`): GpSimd `nc_n_gather`
            on replicated 256-entry SBUF LUTs.
          - `use_scalar_alu_dequant=True` (`DequantMode.SCALAR_ALU_U32`): Vector-Engine `uint32`
            bit-shift/mask E2M1 + E8M0 IEEE-754 decoding without LUT loads.
          - `use_fp8_double_row=False`: BF16 TensorE `nc_matmul` over `[k_tile, F]` (`k_tile <= 128`).
          - `use_fp8_double_row=True`: FP8 `float8_e4m3` TensorE `nc_matmul` with
            `perf_mode=nisa.matmul_perf_mode.double_row` over 3D `[k_half, 2, F]` (`k_half <= 128`,
            256 contraction elements per instruction).

        Args:
            x_t_hbm: Pre-transposed activations `[K, M]` in HBM (`M <= 128`).
            w_packed_hbm: N-Pair packed MXFP4 weights `[K, N//2]` (`uint32`).
            scale_lo_hbm: Per-K-row E8M0 scale indices `[K, N//2]` (`uint32`) for low nibbles.
            scale_hi_hbm: Per-K-row E8M0 scale indices `[K, N//2]` (`uint32`) for high nibbles.
            lut_lo_hbm / lut_hi_hbm / lut_e8m0_hbm: `[128, 256]` replicated float32 LUTs.
            use_fp8_double_row: Enable FP8 TensorE `double_row` mode (`K` must be even).
            use_scalar_alu_dequant: Use Vector-Engine `uint32` ALU decoding instead of LUT gathers.
        """
        k_dim, m_dim = x_t_hbm.shape
        w_k_dim, half_n = w_packed_hbm.shape
        if k_dim != w_k_dim:
            raise ValueError(
                f"K dimension mismatch: x_t_hbm has K={k_dim}, w_packed_hbm has K={w_k_dim}"
            )
        if m_dim <= 0 or m_dim > 128:
            raise ValueError(f"m_dim must be in [1, 128], got {m_dim}")
        if k_dim <= 0 or half_n <= 0:
            raise ValueError(
                f"k_dim and half_n must be positive, got k_dim={k_dim}, half_n={half_n}"
            )
        n_dim = half_n * 2
        p_max = 128
        n_half_tile = min(half_n, 256)
        if half_n % n_half_tile != 0:
            raise ValueError(
                f"half_n ({half_n}) must be divisible by n_half_tile ({n_half_tile}) "
                "to prevent silent column truncation."
            )
        num_n_tiles = half_n // n_half_tile

        if use_fp8_double_row:
            if k_dim % 2 != 0:
                raise ValueError(f"FP8 double_row mode requires even K dimension, got K={k_dim}")
            k_pairs_total = k_dim // 2
            p_tile = min(k_pairs_total, p_max)
            if k_pairs_total % p_tile != 0:
                raise ValueError(
                    f"K//2 ({k_pairs_total}) must be divisible by p_tile ({p_tile}) "
                    "to prevent silent K-tile truncation."
                )
            num_k_tiles = k_pairs_total // p_tile
            x_tile_shape: tuple[int, ...] = (p_tile, 2, m_dim)
            w_tile_shape: tuple[int, ...] = (p_tile, 2, n_half_tile)
            x_src_hbm = x_t_hbm.reshape((k_pairs_total, 2, m_dim))
            w_src_hbm = w_packed_hbm.reshape((k_pairs_total, 2, half_n))
            s_lo_src_hbm = scale_lo_hbm.reshape((k_pairs_total, 2, half_n))
            s_hi_src_hbm = scale_hi_hbm.reshape((k_pairs_total, 2, half_n))
        else:
            p_tile = min(k_dim, p_max)
            if k_dim % p_tile != 0:
                raise ValueError(
                    f"K ({k_dim}) must be divisible by p_tile ({p_tile}) "
                    "to prevent silent K-tile truncation."
                )
            num_k_tiles = k_dim // p_tile
            x_tile_shape = (p_tile, m_dim)
            w_tile_shape = (p_tile, n_half_tile)
            x_src_hbm = x_t_hbm
            w_src_hbm = w_packed_hbm
            s_lo_src_hbm = scale_lo_hbm
            s_hi_src_hbm = scale_hi_hbm

        out_hbm = nl.ndarray((m_dim, n_dim), dtype=nl.float32, buffer=nl.shared_hbm)

        lut_lo_sb: Any = None
        lut_hi_sb: Any = None
        lut_e8m0_sb: Any = None
        if not use_scalar_alu_dequant:
            lut_lo_sb = nl.ndarray((p_tile, 256), dtype=nl.float32, buffer=nl.sbuf)
            lut_hi_sb = nl.ndarray((p_tile, 256), dtype=nl.float32, buffer=nl.sbuf)
            lut_e8m0_sb = nl.ndarray((p_tile, 256), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lut_lo_sb, src=lut_lo_hbm[0:p_tile, 0:256])
            nisa.dma_copy(dst=lut_hi_sb, src=lut_hi_hbm[0:p_tile, 0:256])
            nisa.dma_copy(dst=lut_e8m0_sb, src=lut_e8m0_hbm[0:p_tile, 0:256])

        # 2-slot ping-pong SBUF buffers for DMA || Dequant || TensorE overlap
        w_packed_pp = [
            nl.ndarray(w_tile_shape, dtype=nl.uint32, buffer=nl.sbuf),
            nl.ndarray(w_tile_shape, dtype=nl.uint32, buffer=nl.sbuf),
        ]
        x_t_pp = [
            nl.ndarray(x_tile_shape, dtype=nl.float32, buffer=nl.sbuf),
            nl.ndarray(x_tile_shape, dtype=nl.float32, buffer=nl.sbuf),
        ]
        scale_lo_idx_sb = nl.ndarray(w_tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
        scale_hi_idx_sb = nl.ndarray(w_tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
        w_lo_scaled = nl.ndarray(w_tile_shape, dtype=nl.float32, buffer=nl.sbuf)
        w_hi_scaled = nl.ndarray(w_tile_shape, dtype=nl.float32, buffer=nl.sbuf)

        compute_nl_dtype = nl.float8_e4m3 if use_fp8_double_row else nl.bfloat16
        x_cast_sb = nl.ndarray(x_tile_shape, dtype=compute_nl_dtype, buffer=nl.sbuf)
        w_lo_cast_sb = nl.ndarray(w_tile_shape, dtype=compute_nl_dtype, buffer=nl.sbuf)
        w_hi_cast_sb = nl.ndarray(w_tile_shape, dtype=compute_nl_dtype, buffer=nl.sbuf)
        inv_x_scale = 1.0 / float(fp8_x_scale)
        inv_w_scale = 1.0 / float(fp8_w_scale)
        out_fp8_scale = float(fp8_x_scale) * float(fp8_w_scale)

        for n_idx in range(num_n_tiles):
            n_half_off = n_idx * n_half_tile
            acc_lo_psum = nl.ndarray((m_dim, n_half_tile), dtype=nl.float32, buffer=nl.psum)
            acc_hi_psum = nl.ndarray((m_dim, n_half_tile), dtype=nl.float32, buffer=nl.psum)

            # Prime slot 0 via DMA Engine
            if use_fp8_double_row:
                nisa.dma_copy(
                    dst=w_packed_pp[0],
                    src=w_src_hbm[0:p_tile, 0:2, n_half_off : n_half_off + n_half_tile],
                )
                nisa.dma_copy(dst=x_t_pp[0], src=x_src_hbm[0:p_tile, 0:2, 0:m_dim])
            else:
                nisa.dma_copy(
                    dst=w_packed_pp[0],
                    src=w_src_hbm[0:p_tile, n_half_off : n_half_off + n_half_tile],
                )
                nisa.dma_copy(dst=x_t_pp[0], src=x_src_hbm[0:p_tile, 0:m_dim])

            for k_idx in range(num_k_tiles):
                cur = k_idx % 2
                nxt = (k_idx + 1) % 2
                p_off = k_idx * p_tile

                if k_idx + 1 < num_k_tiles:
                    nxt_p = (k_idx + 1) * p_tile
                    if use_fp8_double_row:
                        nisa.dma_copy(
                            dst=w_packed_pp[nxt],
                            src=w_src_hbm[
                                nxt_p : nxt_p + p_tile,
                                0:2,
                                n_half_off : n_half_off + n_half_tile,
                            ],
                        )
                        nisa.dma_copy(
                            dst=x_t_pp[nxt],
                            src=x_src_hbm[nxt_p : nxt_p + p_tile, 0:2, 0:m_dim],
                        )
                    else:
                        nisa.dma_copy(
                            dst=w_packed_pp[nxt],
                            src=w_src_hbm[
                                nxt_p : nxt_p + p_tile, n_half_off : n_half_off + n_half_tile
                            ],
                        )
                        nisa.dma_copy(
                            dst=x_t_pp[nxt],
                            src=x_src_hbm[nxt_p : nxt_p + p_tile, 0:m_dim],
                        )

                if use_fp8_double_row:
                    nisa.dma_copy(
                        dst=scale_lo_idx_sb,
                        src=s_lo_src_hbm[
                            p_off : p_off + p_tile,
                            0:2,
                            n_half_off : n_half_off + n_half_tile,
                        ],
                    )
                    nisa.dma_copy(
                        dst=scale_hi_idx_sb,
                        src=s_hi_src_hbm[
                            p_off : p_off + p_tile,
                            0:2,
                            n_half_off : n_half_off + n_half_tile,
                        ],
                    )
                else:
                    nisa.dma_copy(
                        dst=scale_lo_idx_sb,
                        src=s_lo_src_hbm[
                            p_off : p_off + p_tile, n_half_off : n_half_off + n_half_tile
                        ],
                    )
                    nisa.dma_copy(
                        dst=scale_hi_idx_sb,
                        src=s_hi_src_hbm[
                            p_off : p_off + p_tile, n_half_off : n_half_off + n_half_tile
                        ],
                    )

                if use_scalar_alu_dequant:
                    lo_nib_u32 = nl.ndarray(w_tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
                    hi_nib_u32 = nl.ndarray(w_tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
                    nisa.tensor_scalar(
                        dst=lo_nib_u32,
                        data=w_packed_pp[cur],
                        op0=nl.bitwise_and,
                        operand0=0x0F,
                        engine=nisa.engine.vector,
                    )
                    nisa.tensor_scalar(
                        dst=hi_nib_u32,
                        data=w_packed_pp[cur],
                        op0=nl.right_shift,
                        operand0=4,
                        op1=nl.bitwise_and,
                        operand1=0x0F,
                        engine=nisa.engine.vector,
                    )
                    w_lo_f32 = _decode_e2m1_u32_sbuf(nisa, nl, lo_nib_u32, w_tile_shape)
                    w_hi_f32 = _decode_e2m1_u32_sbuf(nisa, nl, hi_nib_u32, w_tile_shape)

                    s_lo_bits = nl.ndarray(w_tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
                    s_hi_bits = nl.ndarray(w_tile_shape, dtype=nl.uint32, buffer=nl.sbuf)
                    nisa.tensor_scalar(
                        dst=s_lo_bits,
                        data=scale_lo_idx_sb,
                        op0=nl.left_shift,
                        operand0=23,
                        engine=nisa.engine.vector,
                    )
                    nisa.tensor_scalar(
                        dst=s_hi_bits,
                        data=scale_hi_idx_sb,
                        op0=nl.left_shift,
                        operand0=23,
                        engine=nisa.engine.vector,
                    )
                    s_lo_f32 = nl.ndarray(w_tile_shape, dtype=nl.float32, buffer=nl.sbuf)
                    s_hi_f32 = nl.ndarray(w_tile_shape, dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=s_lo_f32, src=s_lo_bits.view(nl.float32))
                    nisa.tensor_copy(dst=s_hi_f32, src=s_hi_bits.view(nl.float32))
                else:
                    w_lo_f32 = nl.ndarray(w_tile_shape, dtype=nl.float32, buffer=nl.sbuf)
                    w_hi_f32 = nl.ndarray(w_tile_shape, dtype=nl.float32, buffer=nl.sbuf)
                    s_lo_f32 = nl.ndarray(w_tile_shape, dtype=nl.float32, buffer=nl.sbuf)
                    s_hi_f32 = nl.ndarray(w_tile_shape, dtype=nl.float32, buffer=nl.sbuf)
                    # GpSimd Engine nc_n_gather inside SBUF (never touches DMA or PSUM)
                    nisa.nc_n_gather(dst=w_lo_f32, data=lut_lo_sb, indices=w_packed_pp[cur])
                    nisa.nc_n_gather(dst=w_hi_f32, data=lut_hi_sb, indices=w_packed_pp[cur])
                    nisa.nc_n_gather(dst=s_lo_f32, data=lut_e8m0_sb, indices=scale_lo_idx_sb)
                    nisa.nc_n_gather(dst=s_hi_f32, data=lut_e8m0_sb, indices=scale_hi_idx_sb)

                nisa.tensor_tensor(dst=w_lo_scaled, data1=w_lo_f32, data2=s_lo_f32, op=nl.multiply)
                nisa.tensor_tensor(dst=w_hi_scaled, data1=w_hi_f32, data2=s_hi_f32, op=nl.multiply)

                # Cast in SBUF via tensor_copy and accumulate directly into PSUM across K tiles
                accum_flag = k_idx > 0
                if use_fp8_double_row:
                    # Fuse dynamic FP8 scaling + float32 -> float8_e4m3 cast in one tensor_scalar op
                    nisa.tensor_scalar(
                        dst=x_cast_sb,
                        data=x_t_pp[cur],
                        op0=nl.multiply,
                        operand0=inv_x_scale,
                    )
                    nisa.tensor_scalar(
                        dst=w_lo_cast_sb,
                        data=w_lo_scaled,
                        op0=nl.multiply,
                        operand0=inv_w_scale,
                    )
                    nisa.tensor_scalar(
                        dst=w_hi_cast_sb,
                        data=w_hi_scaled,
                        op0=nl.multiply,
                        operand0=inv_w_scale,
                    )
                    nisa.nc_matmul(
                        dst=acc_lo_psum,
                        stationary=x_cast_sb,
                        moving=w_lo_cast_sb,
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=accum_flag,
                    )
                    nisa.nc_matmul(
                        dst=acc_hi_psum,
                        stationary=x_cast_sb,
                        moving=w_hi_cast_sb,
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=accum_flag,
                    )
                else:
                    nisa.tensor_copy(dst=x_cast_sb, src=x_t_pp[cur])
                    nisa.tensor_copy(dst=w_lo_cast_sb, src=w_lo_scaled)
                    nisa.tensor_copy(dst=w_hi_cast_sb, src=w_hi_scaled)
                    nisa.nc_matmul(
                        dst=acc_lo_psum,
                        stationary=x_cast_sb,
                        moving=w_lo_cast_sb,
                        accumulate=accum_flag,
                    )
                    nisa.nc_matmul(
                        dst=acc_hi_psum,
                        stationary=x_cast_sb,
                        moving=w_hi_cast_sb,
                        accumulate=accum_flag,
                    )

            acc_lo_sb = nl.ndarray((m_dim, n_half_tile), dtype=nl.float32, buffer=nl.sbuf)
            acc_hi_sb = nl.ndarray((m_dim, n_half_tile), dtype=nl.float32, buffer=nl.sbuf)
            if use_fp8_double_row:
                nisa.tensor_scalar(
                    dst=acc_lo_sb,
                    data=acc_lo_psum,
                    op0=nl.multiply,
                    operand0=out_fp8_scale,
                )
                nisa.tensor_scalar(
                    dst=acc_hi_sb,
                    data=acc_hi_psum,
                    op0=nl.multiply,
                    operand0=out_fp8_scale,
                )
            else:
                nisa.tensor_copy(dst=acc_lo_sb, src=acc_lo_psum)
                nisa.tensor_copy(dst=acc_hi_sb, src=acc_hi_psum)

            nisa.dma_copy(
                dst=out_hbm[0:m_dim, n_half_off : n_half_off + n_half_tile],
                src=acc_lo_sb,
            )
            nisa.dma_copy(
                dst=out_hbm[0:m_dim, half_n + n_half_off : half_n + n_half_off + n_half_tile],
                src=acc_hi_sb,
            )

        return out_hbm

    return nki.jit(compile_config=compile_cfg)(_trn2_mxfp4_fused_gemm_kernel)


def get_trn2_mxfp4_nki_kernel(
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> Any:
    """Return cached `@nki.jit(compile_config=...)` Trainium2 MXFP4 GEMM kernel for `allocator_mode`."""
    if not is_nki_sdk_available():
        return None
    if allocator_mode not in _TRN2_MXFP4_KERNEL_CACHE:
        _TRN2_MXFP4_KERNEL_CACHE[allocator_mode] = _define_trn2_mxfp4_nki_kernel(allocator_mode)
    return _TRN2_MXFP4_KERNEL_CACHE[allocator_mode]


trn2_mxfp4_fused_gemm_nki: Any = get_trn2_mxfp4_nki_kernel(AllocatorMode.COLORING)


def simulate_trn2_mxfp4_gemm(
    x: NDArray[np.float32],
    w_packed: NDArray[np.uint8],
    w_scales: NDArray[np.uint8],
    *,
    compute_dtype: Literal["fp8", "bf16"] = "bf16",
    dequant_mode: DequantMode = DequantMode.LUT256_GATHER,
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
    block_size: int = OCP_MXFP4_BLOCK_SIZE,
) -> NDArray[np.float32]:
    """Run real `nki.simulate` for `trn2_mxfp4_fused_gemm_nki` honoring `dequant_mode` & `CompileConfig`."""
    if x.ndim != 2 or w_packed.ndim != 2 or x.shape[1] != w_packed.shape[0]:
        raise ValueError(
            f"Incompatible GEMM shapes: x={x.shape}, w_packed={w_packed.shape}"
        )
    m_dim, k_dim = x.shape
    _, half_n = w_packed.shape
    validate_trn2_mxfp4_gemm_shapes(
        m_dim,
        k_dim,
        half_n,
        use_fp8_double_row=(compute_dtype == "fp8"),
    )

    kernel = get_trn2_mxfp4_nki_kernel(allocator_mode)
    if not is_nki_sdk_available() or kernel is None:
        raise RuntimeError(
            "AWS Neuron NKI SDK (`nki.simulate`) is not installed in this environment."
        )

    nki = importlib.import_module("nki")

    scales_expanded = np.repeat(w_scales, block_size, axis=0)[:k_dim, :]
    scale_lo = np.ascontiguousarray(scales_expanded[:, :half_n].astype(np.uint32))
    scale_hi = np.ascontiguousarray(scales_expanded[:, half_n:].astype(np.uint32))
    w_packed_u32 = np.ascontiguousarray(w_packed.astype(np.uint32))
    x_t_f32 = np.ascontiguousarray(x.T.astype(np.float32))

    tables = build_lut256_tables()
    lut_lo_rep = np.broadcast_to(tables.lut_lo[None, :], (SBUF_PARTITIONS, 256)).copy()
    lut_hi_rep = np.broadcast_to(tables.lut_hi[None, :], (SBUF_PARTITIONS, 256)).copy()
    lut_e8m0_rep = np.broadcast_to(tables.lut_e8m0[None, :], (SBUF_PARTITIONS, 256)).copy()

    fp8_x_scale = 1.0
    fp8_w_scale = 1.0
    if compute_dtype == "fp8":
        x_amax = float(np.max(np.abs(x_t_f32))) if x_t_f32.size else 0.0
        w_deq = np.asarray(
            dequantize_mxfp4(
                w_packed,
                w_scales,
                block_size=block_size,
                scale_axis=0,
                pack_layout="npair",
                lut_tables=tables,
                out_dtype="fp32",
            ),
            dtype=np.float32,
        )
        w_amax = float(np.max(np.abs(w_deq))) if w_deq.size else 0.0
        fp8_x_scale = max(x_amax / TRN2_FP8_E4M3_MAX, 1e-12)
        fp8_w_scale = max(w_amax / TRN2_FP8_E4M3_MAX, 1e-12)

    sim_fn = nki.simulate(kernel)
    out = sim_fn(
        x_t_f32,
        w_packed_u32,
        scale_lo,
        scale_hi,
        lut_lo_rep,
        lut_hi_rep,
        lut_e8m0_rep,
        use_fp8_double_row=(compute_dtype == "fp8"),
        use_scalar_alu_dequant=(dequant_mode == DequantMode.SCALAR_ALU_U32),
        fp8_x_scale=fp8_x_scale,
        fp8_w_scale=fp8_w_scale,
    )
    return np.asarray(out, dtype=np.float32)
