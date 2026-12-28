# SPDX-License-Identifier: Apache-2.0
"""Inter-Stage Pipeline Transport Selector (Phase 1 POSIX SHM <-> Phase 2 Static Mailbox)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from nki_box.contracts.placement import (
    MAILBOX_BUCKET_BYTES,
    PPTransportKind,
    StaticMailboxBucket,
)


@dataclass(frozen=True)
class MailboxTransferPlan:
    """Static-shape transfer plan mapping a payload onto fixed 1MB / 8MB / 32MB mailbox buckets."""

    transport: PPTransportKind
    bucket: StaticMailboxBucket | None
    chunk_count: int
    raw_bytes: int
    padded_bytes: int
    shm_path: str | None = None


class InterStageTransportSelector:
    """Manages inter-stage PP activation transport without mutating chip placement.

    - Phase 1: ``posix_shm_stage_workers`` using deterministic POSIX shared-memory rings
      under ``posix_shm_dir`` (e.g., ``/dev/shm/nki-box``).
    - Phase 2: ``nki_comm_static_mailbox`` selecting static ``1MB / 8MB / 32MB`` buckets
      over 1-hop ``NeuronLink-v3`` P2P links.
    """

    def __init__(
        self,
        *,
        transport: PPTransportKind = PPTransportKind.POSIX_SHM_STAGE_WORKERS,
        posix_shm_dir: str = "/dev/shm/nki-box",
        mailbox_buckets: list[StaticMailboxBucket] | None = None,
    ) -> None:
        buckets: list[StaticMailboxBucket] = (
            list(mailbox_buckets) if mailbox_buckets is not None else ["1MB", "8MB", "32MB"]
        )
        if not buckets:
            raise ValueError("At least one StaticMailboxBucket must be configured")

        # Sort configured buckets ascending by byte capacity for smallest-fit selection.
        self._buckets: list[StaticMailboxBucket] = sorted(
            buckets,
            key=lambda b: MAILBOX_BUCKET_BYTES[b],
        )
        self._transport = transport
        self._posix_shm_dir = posix_shm_dir
        self._last_bucket: StaticMailboxBucket | None = None
        self._hop_latencies_us: deque[float] = deque(maxlen=512)

    @property
    def active_transport(self) -> PPTransportKind:
        return self._transport

    @property
    def configured_buckets(self) -> list[StaticMailboxBucket]:
        return list(self._buckets)

    @property
    def active_mailbox_bucket(self) -> StaticMailboxBucket | None:
        if self._transport != PPTransportKind.NKI_COMM_STATIC_MAILBOX:
            return None
        return self._last_bucket

    def switch_transport(self, target: PPTransportKind) -> PPTransportKind:
        """Switch Phase 1 <-> Phase 2 inter-stage transport without altering chip topology."""
        self._transport = target
        if target != PPTransportKind.NKI_COMM_STATIC_MAILBOX:
            self._last_bucket = None
        return self._transport

    def select_mailbox_bucket(self, payload_bytes: int) -> StaticMailboxBucket:
        """Select the smallest static mailbox bucket that fits ``payload_bytes`` (or largest)."""
        if payload_bytes < 0:
            raise ValueError("payload_bytes must be >= 0")
        for bucket in self._buckets:
            if payload_bytes <= MAILBOX_BUCKET_BYTES[bucket]:
                self._last_bucket = bucket
                return bucket
        largest = self._buckets[-1]
        self._last_bucket = largest
        return largest

    def posix_shm_segment_path(
        self,
        *,
        pool_id: str,
        src_stage: int,
        dst_stage: int,
        microbatch_slot: int,
    ) -> str:
        """Deterministic POSIX SHM ring path for Phase 1 stage handoff."""
        safe_pool = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in pool_id)
        filename = f"{safe_pool}_s{src_stage}_to_s{dst_stage}_mb{microbatch_slot}.shm"
        return str(Path(self._posix_shm_dir) / filename)

    def plan_transfer(
        self,
        *,
        pool_id: str,
        src_stage: int,
        dst_stage: int,
        payload_bytes: int,
        microbatch_slot: int = 0,
    ) -> MailboxTransferPlan:
        """Build a concrete inter-stage handoff plan for the currently active transport."""
        if payload_bytes < 0:
            raise ValueError("payload_bytes must be >= 0")

        if self._transport == PPTransportKind.NONE:
            return MailboxTransferPlan(
                transport=PPTransportKind.NONE,
                bucket=None,
                chunk_count=0,
                raw_bytes=payload_bytes,
                padded_bytes=payload_bytes,
            )

        if self._transport == PPTransportKind.POSIX_SHM_STAGE_WORKERS:
            shm_path = self.posix_shm_segment_path(
                pool_id=pool_id,
                src_stage=src_stage,
                dst_stage=dst_stage,
                microbatch_slot=microbatch_slot,
            )
            return MailboxTransferPlan(
                transport=PPTransportKind.POSIX_SHM_STAGE_WORKERS,
                bucket=None,
                chunk_count=1 if payload_bytes > 0 else 0,
                raw_bytes=payload_bytes,
                padded_bytes=payload_bytes,
                shm_path=shm_path,
            )

        bucket = self.select_mailbox_bucket(payload_bytes)
        bucket_cap = MAILBOX_BUCKET_BYTES[bucket]
        chunk_count = max(1, math.ceil(payload_bytes / bucket_cap)) if payload_bytes > 0 else 1
        return MailboxTransferPlan(
            transport=PPTransportKind.NKI_COMM_STATIC_MAILBOX,
            bucket=bucket,
            chunk_count=chunk_count,
            raw_bytes=payload_bytes,
            padded_bytes=chunk_count * bucket_cap,
        )

    def record_hop_latency_us(self, latency_us: float) -> None:
        """Record an actually measured inter-stage hop latency in microseconds."""
        if latency_us < 0.0:
            raise ValueError("latency_us must be >= 0")
        self._hop_latencies_us.append(latency_us)

    def median_hop_latency_us(self) -> float | None:
        """Return median measured hop latency, or None if no real hops were measured (Rule 0)."""
        if not self._hop_latencies_us:
            return None
        return float(median(self._hop_latencies_us))
