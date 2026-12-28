# SPDX-License-Identifier: Apache-2.0
"""Load-time N-Pair MXFP4 tensor sharder and pre-packer across Tensor Parallel (TP) ranks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from nki_box.kernels.mxfp4.format_ocp import (
    OCP_MXFP4_BLOCK_SIZE,
    dequantize_mxfp4,
    pack_mxfp4_npair,
    quantize_to_mxfp4,
    unpack_mxfp4_adjacent,
)


@dataclass(frozen=True, slots=True)
class TpMXFP4Shard:
    """Single TP-rank MXFP4 weight shard in Load-time N-Pair packed layout."""

    tp_rank: int
    tp_degree: int
    shard_dim: Literal["col", "row"]
    packed_npair: NDArray[np.uint8]
    scales_e8m0: NDArray[np.uint8]
    local_shape: tuple[int, int]
    global_shape: tuple[int, int]
    block_size: int = OCP_MXFP4_BLOCK_SIZE


def shard_and_pack_mxfp4_for_tp(
    weights: NDArray[np.floating[Any]],
    *,
    tp_degree: int,
    shard_dim: Literal["col", "row"] = "col",
    block_size: int = OCP_MXFP4_BLOCK_SIZE,
) -> list[TpMXFP4Shard]:
    """Shard a `[K, N]` weight matrix across `tp_degree` ranks and pre-pack in N-Pair MXFP4 layout.

    - `shard_dim="col"`: Column-parallel (QKV / gate_proj / up_proj), splits `N` evenly across ranks.
    - `shard_dim="row"`: Row-parallel (o_proj / down_proj), splits `K` evenly across ranks.
    """
    arr = np.asarray(weights, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix [K, N], got shape {arr.shape}")
    if tp_degree < 1:
        raise ValueError(f"tp_degree must be >= 1, got {tp_degree}")

    k_dim, n_dim = arr.shape
    shards: list[TpMXFP4Shard] = []

    if shard_dim == "col":
        if n_dim % tp_degree != 0:
            raise ValueError(f"N={n_dim} must be divisible by tp_degree={tp_degree}")
        local_n = n_dim // tp_degree
        if local_n % 2 != 0:
            raise ValueError(
                f"Per-rank N={local_n} must be even for N-pair nibble pre-packing."
            )
        if k_dim % block_size != 0:
            raise ValueError(f"K={k_dim} must be divisible by block_size={block_size}")
        for rank in range(tp_degree):
            sub = arr[:, rank * local_n : (rank + 1) * local_n]
            mx = quantize_to_mxfp4(sub, block_size=block_size, scale_axis=0, pack_layout="npair")
            shards.append(
                TpMXFP4Shard(
                    tp_rank=rank,
                    tp_degree=tp_degree,
                    shard_dim="col",
                    packed_npair=mx.packed,
                    scales_e8m0=mx.scales,
                    local_shape=(k_dim, local_n),
                    global_shape=(k_dim, n_dim),
                    block_size=block_size,
                )
            )
    else:
        if k_dim % tp_degree != 0:
            raise ValueError(f"K={k_dim} must be divisible by tp_degree={tp_degree}")
        local_k = k_dim // tp_degree
        if local_k % block_size != 0:
            raise ValueError(
                f"Per-rank K={local_k} must be divisible by block_size={block_size}"
            )
        if n_dim % 2 != 0:
            raise ValueError(f"N={n_dim} must be even for N-pair nibble pre-packing.")
        for rank in range(tp_degree):
            sub = arr[rank * local_k : (rank + 1) * local_k, :]
            mx = quantize_to_mxfp4(sub, block_size=block_size, scale_axis=0, pack_layout="npair")
            shards.append(
                TpMXFP4Shard(
                    tp_rank=rank,
                    tp_degree=tp_degree,
                    shard_dim="row",
                    packed_npair=mx.packed,
                    scales_e8m0=mx.scales,
                    local_shape=(local_k, n_dim),
                    global_shape=(k_dim, n_dim),
                    block_size=block_size,
                )
            )

    return shards


def repack_adjacent_mxfp4_for_tp(
    packed_adjacent: NDArray[np.uint8],
    scales_e8m0: NDArray[np.uint8],
    *,
    tp_degree: int,
    shard_dim: Literal["col", "row"] = "col",
    block_size: int = OCP_MXFP4_BLOCK_SIZE,
) -> list[TpMXFP4Shard]:
    """Losslessly convert pre-quantized adjacent-packed MXFP4 checkpoints into N-Pair TP shards."""
    nibbles = unpack_mxfp4_adjacent(packed_adjacent)
    k_dim, n_dim = nibbles.shape
    scales = np.asarray(scales_e8m0, dtype=np.uint8)
    if scales.shape != (k_dim // block_size, n_dim):
        raise ValueError(
            f"Expected scales shape {(k_dim // block_size, n_dim)}, got {scales.shape}"
        )

    shards: list[TpMXFP4Shard] = []
    if shard_dim == "col":
        if n_dim % tp_degree != 0 or (n_dim // tp_degree) % 2 != 0:
            raise ValueError(
                f"N={n_dim} must divide evenly into even per-rank slices for tp_degree={tp_degree}"
            )
        local_n = n_dim // tp_degree
        for rank in range(tp_degree):
            c0, c1 = rank * local_n, (rank + 1) * local_n
            shards.append(
                TpMXFP4Shard(
                    tp_rank=rank,
                    tp_degree=tp_degree,
                    shard_dim="col",
                    packed_npair=pack_mxfp4_npair(nibbles[:, c0:c1]),
                    scales_e8m0=np.ascontiguousarray(scales[:, c0:c1]),
                    local_shape=(k_dim, local_n),
                    global_shape=(k_dim, n_dim),
                    block_size=block_size,
                )
            )
    else:
        if k_dim % tp_degree != 0 or (k_dim // tp_degree) % block_size != 0:
            raise ValueError(
                f"K={k_dim} must divide evenly into block_size={block_size}-aligned slices "
                f"for tp_degree={tp_degree}"
            )
        local_k = k_dim // tp_degree
        local_blocks = local_k // block_size
        for rank in range(tp_degree):
            r0, r1 = rank * local_k, (rank + 1) * local_k
            b0, b1 = rank * local_blocks, (rank + 1) * local_blocks
            shards.append(
                TpMXFP4Shard(
                    tp_rank=rank,
                    tp_degree=tp_degree,
                    shard_dim="row",
                    packed_npair=pack_mxfp4_npair(nibbles[r0:r1, :]),
                    scales_e8m0=np.ascontiguousarray(scales[b0:b1, :]),
                    local_shape=(local_k, n_dim),
                    global_shape=(k_dim, n_dim),
                    block_size=block_size,
                )
            )

    return shards


def reconstruct_dequantized_from_tp_shards(shards: list[TpMXFP4Shard]) -> NDArray[np.float32]:
    """Reassemble and dequantize all TP shards back into the global `[K, N]` FP32 matrix."""
    if not shards:
        raise ValueError("shards list must not be empty.")
    ordered = sorted(shards, key=lambda s: s.tp_rank)
    shard_dim = ordered[0].shard_dim
    parts = [
        np.asarray(
            dequantize_mxfp4(
                s.packed_npair,
                s.scales_e8m0,
                block_size=s.block_size,
                scale_axis=0,
                pack_layout="npair",
                out_dtype="fp32",
            ),
            dtype=np.float32,
        )
        for s in ordered
    ]
    axis = 1 if shard_dim == "col" else 0
    return np.ascontiguousarray(np.concatenate(parts, axis=axis))
