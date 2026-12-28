# SPDX-License-Identifier: Apache-2.0
"""Primitive #5a: NKI-Comm 1-Hop Snake P2P (`ncc.collective_permute`) & Static Mailbox Buckets."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nki_box.contracts.placement import MAILBOX_BUCKET_BYTES, StaticMailboxBucket
from nki_box.kernels.dispatch import is_nki_sdk_available

ORDERED_MAILBOX_BUCKETS: tuple[StaticMailboxBucket, ...] = ("1MB", "8MB", "32MB")


@dataclass(frozen=True, slots=True)
class MailboxBucketSpec:
    """Static mailbox bucket capacity specification for fixed-shape P2P collectives."""

    bucket: StaticMailboxBucket
    capacity_bytes: int
    max_tokens: int
    hidden_size: int
    dtype_bytes: int


def select_mailbox_bucket(payload_bytes: int) -> StaticMailboxBucket:
    """Select the smallest static mailbox bucket (`1MB`, `8MB`, `32MB`) fitting `payload_bytes`."""
    if payload_bytes < 0:
        raise ValueError(f"payload_bytes must be non-negative, got {payload_bytes}")
    for bucket in ORDERED_MAILBOX_BUCKETS:
        if payload_bytes <= MAILBOX_BUCKET_BYTES[bucket]:
            return bucket
    max_bytes = MAILBOX_BUCKET_BYTES["32MB"]
    raise ValueError(
        f"payload_bytes={payload_bytes} exceeds maximum static mailbox bucket 32MB ({max_bytes} B). "
        "Chunk micro-batch tokens before inter-stage transfer."
    )


def mailbox_token_capacity(
    bucket: StaticMailboxBucket,
    hidden_size: int,
    dtype_bytes: int = 2,
) -> int:
    """Return exact token count fitting inside `bucket` for `[tokens, hidden_size]` activations."""
    if hidden_size <= 0 or dtype_bytes <= 0:
        raise ValueError("hidden_size and dtype_bytes must be positive integers.")
    row_bytes = hidden_size * dtype_bytes
    return MAILBOX_BUCKET_BYTES[bucket] // row_bytes


def mailbox_bucket_table(
    hidden_size: int,
    dtype_bytes: int = 2,
) -> dict[StaticMailboxBucket, MailboxBucketSpec]:
    """Build exact static mailbox token capacity table across `1MB`, `8MB`, and `32MB` tiers."""
    return {
        bucket: MailboxBucketSpec(
            bucket=bucket,
            capacity_bytes=MAILBOX_BUCKET_BYTES[bucket],
            max_tokens=mailbox_token_capacity(bucket, hidden_size, dtype_bytes),
            hidden_size=hidden_size,
            dtype_bytes=dtype_bytes,
        )
        for bucket in ORDERED_MAILBOX_BUCKETS
    }


def build_snake_pp_tp_pairs(
    pp_degree: int = 5,
    tp_degree: int = 8,
    *,
    wrap_ring: bool = False,
) -> list[tuple[int, int]]:
    """Build 1-hop stage-to-stage `(src_rank, dst_rank)` pairs for Snake `PP x TP` topology.

    Each TP rank `r in 0..tp_degree-1` in stage `s` sends directly to the matching TP rank `r`
    in stage `s + 1` (`src = s * tp + r -> dst = (s + 1) * tp + r`), preserving 1-hop locality
    on the 4x4 2D Torus Snake layout (`world_size = pp_degree * tp_degree`, e.g., `5 x 8 = 40`).
    """
    if pp_degree < 2 or tp_degree < 1:
        raise ValueError(f"Expected pp_degree >= 2 and tp_degree >= 1, got PP={pp_degree}, TP={tp_degree}")
    pairs: list[tuple[int, int]] = []
    num_hops = pp_degree if wrap_ring else (pp_degree - 1)
    for stage in range(num_hops):
        next_stage = (stage + 1) % pp_degree
        for tp_rank in range(tp_degree):
            src = stage * tp_degree + tp_rank
            dst = next_stage * tp_degree + tp_rank
            pairs.append((src, dst))
    return pairs


def pack_into_static_mailbox(
    tensor: NDArray[np.floating[Any]],
    *,
    bucket: StaticMailboxBucket | None = None,
) -> tuple[NDArray[np.uint8], StaticMailboxBucket, int]:
    """Pack a contiguous tensor into a fixed-size static mailbox byte buffer (zero-padded)."""
    arr = np.ascontiguousarray(tensor)
    raw = arr.view(np.uint8).reshape(-1)
    payload_bytes = int(raw.size)
    chosen = select_mailbox_bucket(payload_bytes) if bucket is None else bucket
    cap_bytes = MAILBOX_BUCKET_BYTES[chosen]
    if payload_bytes > cap_bytes:
        raise ValueError(
            f"Tensor payload ({payload_bytes} B) does not fit in mailbox bucket {chosen} ({cap_bytes} B)."
        )
    buf = np.zeros(cap_bytes, dtype=np.uint8)
    buf[:payload_bytes] = raw
    return buf, chosen, payload_bytes


def unpack_from_static_mailbox(
    mailbox_buf: NDArray[np.uint8],
    *,
    shape: tuple[int, ...],
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
) -> NDArray[Any]:
    """Slice exact valid activation tensor back out of a fixed-size static mailbox buffer."""
    np_dtype = np.dtype(dtype)
    elems = 1
    for d in shape:
        elems *= d
    payload_bytes = elems * np_dtype.itemsize
    if payload_bytes > mailbox_buf.size:
        raise ValueError(
            f"Requested {payload_bytes} B exceeds mailbox buffer size {mailbox_buf.size} B."
        )
    return mailbox_buf[:payload_bytes].view(np_dtype).reshape(shape).copy()


def reference_snake_p2p_exchange(
    rank_send_buffers: dict[int, NDArray[np.float32]],
    *,
    pp_degree: int = 5,
    tp_degree: int = 8,
    wrap_ring: bool = False,
) -> tuple[dict[int, NDArray[np.float32]], StaticMailboxBucket]:
    """Exact NumPy golden reference for 1-hop `collective_permute` over static mailbox buckets."""
    world_size = pp_degree * tp_degree
    if len(rank_send_buffers) != world_size:
        raise ValueError(
            f"Expected {world_size} rank buffers (PP={pp_degree} x TP={tp_degree}), "
            f"got {len(rank_send_buffers)}"
        )

    sample = next(iter(rank_send_buffers.values()))
    sample_shape = sample.shape
    sample_dtype = sample.dtype
    chosen_bucket = select_mailbox_bucket(sample.nbytes)

    packed_mailboxes: dict[int, NDArray[np.uint8]] = {}
    for rank, tensor in rank_send_buffers.items():
        if tensor.shape != sample_shape or tensor.dtype != sample_dtype:
            raise ValueError(f"Rank {rank} tensor shape/dtype mismatch against static mailbox shape.")
        mb, _, _ = pack_into_static_mailbox(tensor, bucket=chosen_bucket)
        packed_mailboxes[rank] = mb

    pairs = build_snake_pp_tp_pairs(pp_degree=pp_degree, tp_degree=tp_degree, wrap_ring=wrap_ring)
    received: dict[int, NDArray[np.float32]] = {
        rank: np.zeros(sample_shape, dtype=sample_dtype) for rank in range(world_size)
    }
    for src, dst in pairs:
        received[dst] = unpack_from_static_mailbox(
            packed_mailboxes[src], shape=sample_shape, dtype=sample_dtype
        )
    return received, chosen_bucket


def _define_nki_comm_p2p_kernel() -> Any:
    """Construct the real `@nki.jit` 1-hop `ncc.collective_permute` kernel when NKI SDK is present."""
    if not is_nki_sdk_available():
        return None

    nki = importlib.import_module("nki")
    ncc = importlib.import_module("nki.collectives")
    nisa = importlib.import_module("nki.isa")
    nl = importlib.import_module("nki.language")

    def _nki_comm_p2p_send_recv_kernel(
        send_mailbox_hbm: Any,
        source_target_pairs: list[tuple[int, int]],
    ) -> Any:
        """1-hop inter-stage mailbox exchange via `ncc.collective_permute` on NeuronLink-v3."""
        src_priv = nl.ndarray(
            send_mailbox_hbm.shape,
            dtype=send_mailbox_hbm.dtype,
            buffer=nl.private_hbm,
        )
        recv_mailbox_hbm = nl.ndarray(
            send_mailbox_hbm.shape,
            dtype=send_mailbox_hbm.dtype,
            buffer=nl.shared_hbm,
        )
        nisa.dma_copy(dst=src_priv, src=send_mailbox_hbm)
        ncc.collective_permute(
            srcs=[src_priv],
            dsts=[recv_mailbox_hbm],
            source_target_pairs=source_target_pairs,
        )
        return recv_mailbox_hbm

    return nki.jit(_nki_comm_p2p_send_recv_kernel)


nki_comm_p2p_send_recv_nki: Any = _define_nki_comm_p2p_kernel()


def run_multi_rank_p2p_simulation(
    rank_inputs: list[NDArray[np.float32]],
    *,
    pp_degree: int = 2,
    tp_degree: int = 2,
    wrap_ring: bool = True,
) -> list[NDArray[np.float32]]:
    """Execute real `nki.multi_rank_simulate` for Snake `PP x TP` P2P. Requires NKI SDK."""
    if not is_nki_sdk_available() or nki_comm_p2p_send_recv_nki is None:
        raise RuntimeError(
            "AWS Neuron NKI SDK (`nki.multi_rank_simulate`) is not installed in this environment."
        )
    nki = importlib.import_module("nki")

    world_size = pp_degree * tp_degree
    if len(rank_inputs) != world_size:
        raise ValueError(f"Expected {world_size} per-rank inputs, got {len(rank_inputs)}")

    pairs = build_snake_pp_tp_pairs(pp_degree=pp_degree, tp_degree=tp_degree, wrap_ring=wrap_ring)
    per_rank_inputs = [
        ((np.ascontiguousarray(arr.astype(np.float32)),), {"source_target_pairs": pairs})
        for arr in rank_inputs
    ]
    outputs = nki.multi_rank_simulate(
        nki_comm_p2p_send_recv_nki,
        world_size=world_size,
        per_rank_inputs=per_rank_inputs,
    )
    return [np.asarray(out, dtype=np.float32) for out in outputs]
