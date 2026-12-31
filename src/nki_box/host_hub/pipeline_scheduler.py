# SPDX-License-Identifier: Apache-2.0
"""Layer 3B Micro-Batch Pipeline Scheduler with Chunked Prefill and Drain Admission Control."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field


class DrainRejectError(RuntimeError):
    """Raised when admission is attempted while the scheduler is draining for Spot reclamation."""


class CapacityRejectError(RuntimeError):
    """Raised when the scheduler's active micro-batch slots are full."""


@dataclass(frozen=True)
class PrefillChunk:
    """Single bounded prefill slice preventing Head-of-Line Blocking during Decode."""

    request_id: str
    chunk_index: int
    token_start: int
    token_count: int
    is_last_chunk: bool


@dataclass
class MicroBatchTicket:
    """Active in-flight request ticket tracked by the pipeline scheduler."""

    request_id: str
    pool_id: str
    prompt_tokens: int
    admitted_at_monotonic: float
    remaining_prefill_chunks: deque[PrefillChunk] = field(default_factory=deque)
    in_decode: bool = False
    decode_tokens_generated: int = 0


@dataclass(frozen=True)
class InterleavedTick:
    """Output of one scheduling tick: decode slots interleaved with at most one prefill chunk."""

    decode_request_ids: list[str]
    prefill_chunk: PrefillChunk | None
    active_microbatches: int
    pipeline_saturated: bool


@dataclass(frozen=True)
class SchedulerOccupancy:
    """Live slot occupancy snapshot for telemetry and admission diagnostics."""

    active_microbatches: int
    active_prefill_requests: int
    active_decode_slots: int
    pending_prefill_chunks: int
    max_concurrent_slots: int
    configured_min_microbatches: int
    pp_degree: int
    pipeline_saturated: bool
    draining: bool
    total_admitted: int
    total_completed: int
    total_rejected_draining: int


class MicroBatchPipelineScheduler:
    """Coordinates PP micro-batching (M >= min_microbatches), Chunked Prefill, and graceful drain.

    Runs strictly on Host CPU (0 GiB HBM3e). Enforces chunked prefill so long prompts never starve
    active decode micro-batches, and immediately halts new admissions when ``begin_drain()`` fires
    while allowing already-admitted requests to drain cleanly.
    """

    def __init__(
        self,
        *,
        pp_degree: int = 5,
        min_microbatches: int = 5,
        chunked_prefill_tokens: int = 1024,
        max_concurrent_slots: int = 64,
    ) -> None:
        if pp_degree < 1:
            raise ValueError("pp_degree must be >= 1")
        if min_microbatches < 1:
            raise ValueError("min_microbatches must be >= 1")
        if chunked_prefill_tokens < 128:
            raise ValueError("chunked_prefill_tokens must be >= 128")
        if max_concurrent_slots < min_microbatches:
            raise ValueError("max_concurrent_slots must be >= min_microbatches")

        self.pp_degree = pp_degree
        self.min_microbatches = max(min_microbatches, pp_degree) if pp_degree > 1 else min_microbatches
        self.chunked_prefill_tokens = chunked_prefill_tokens
        self.max_concurrent_slots = max_concurrent_slots

        self._draining = False
        self._active: dict[str, MicroBatchTicket] = {}
        self._prefill_queue: deque[str] = deque()
        self._total_admitted = 0
        self._total_completed = 0
        self._total_rejected_draining = 0

    @property
    def is_draining(self) -> bool:
        return self._draining

    @property
    def in_flight_count(self) -> int:
        return len(self._active)

    def can_admit(self) -> bool:
        return (not self._draining) and (len(self._active) < self.max_concurrent_slots)

    def begin_drain(self) -> None:
        """Stop admitting new micro-batches while allowing active in-flight streams to complete."""
        self._draining = True

    def resume_admission(self) -> None:
        """Re-open admission after Spot switchback or drain cancellation."""
        self._draining = False

    def plan_prefill_chunks(self, request_id: str, prompt_tokens: int) -> list[PrefillChunk]:
        """Split a prompt into bounded chunks of ``chunked_prefill_tokens`` tokens."""
        total = max(1, prompt_tokens)
        num_chunks = math.ceil(total / self.chunked_prefill_tokens)
        chunks: list[PrefillChunk] = []
        for idx in range(num_chunks):
            start = idx * self.chunked_prefill_tokens
            count = min(self.chunked_prefill_tokens, total - start)
            chunks.append(
                PrefillChunk(
                    request_id=request_id,
                    chunk_index=idx,
                    token_start=start,
                    token_count=count,
                    is_last_chunk=(idx == num_chunks - 1),
                )
            )
        return chunks

    def admit(self, request_id: str, prompt_tokens: int, pool_id: str) -> MicroBatchTicket:
        """Admit a new request into the micro-batch scheduler."""
        if self._draining:
            self._total_rejected_draining += 1
            raise DrainRejectError(f"Scheduler is draining; rejecting new request {request_id}")
        if request_id in self._active:
            raise ValueError(f"Request {request_id} is already active in scheduler")
        if len(self._active) >= self.max_concurrent_slots:
            raise CapacityRejectError(
                f"Scheduler at capacity ({self.max_concurrent_slots} concurrent micro-batches)"
            )

        chunks = self.plan_prefill_chunks(request_id, prompt_tokens)
        ticket = MicroBatchTicket(
            request_id=request_id,
            pool_id=pool_id,
            prompt_tokens=max(1, prompt_tokens),
            admitted_at_monotonic=time.monotonic(),
            remaining_prefill_chunks=deque(chunks),
            in_decode=False,
        )
        self._active[request_id] = ticket
        self._prefill_queue.append(request_id)
        self._total_admitted += 1
        return ticket

    def interleave_step(self) -> InterleavedTick:
        """Advance one pipeline tick: schedule all decode tickets + at most one prefill chunk.

        Interleaving at most one bounded prefill chunk per tick guarantees active decode streams
        never suffer Head-of-Line Blocking when a long-context prompt arrives.
        """
        decode_ids = [req_id for req_id, ticket in self._active.items() if ticket.in_decode]
        for req_id in decode_ids:
            self._active[req_id].decode_tokens_generated += 1

        chosen_chunk: PrefillChunk | None = None
        while self._prefill_queue:
            candidate_id = self._prefill_queue.popleft()
            ticket = self._active.get(candidate_id)
            if ticket is None or not ticket.remaining_prefill_chunks:
                continue
            chosen_chunk = ticket.remaining_prefill_chunks.popleft()
            if ticket.remaining_prefill_chunks:
                # Round-robin back of queue so no single long prompt monopolizes prefill slots.
                self._prefill_queue.append(candidate_id)
            else:
                ticket.in_decode = True
            break

        active_count = len(self._active)
        return InterleavedTick(
            decode_request_ids=decode_ids,
            prefill_chunk=chosen_chunk,
            active_microbatches=active_count,
            pipeline_saturated=active_count >= self.min_microbatches,
        )

    def complete(self, request_id: str) -> MicroBatchTicket | None:
        """Release an active request slot and prune it from ``_prefill_queue`` cleanly."""
        ticket = self._active.pop(request_id, None)
        if ticket is not None:
            self._total_completed += 1
        if self._prefill_queue:
            self._prefill_queue = deque(
                rid for rid in self._prefill_queue if rid != request_id and rid in self._active
            )
        return ticket

    def pool_metrics_snapshot(self, pool_id: str) -> tuple[int, int, int]:
        """Return ``(inflight_requests, queue_depth, active_tokens)`` for ``pool_id``.

        ``queue_depth`` counts queued prefill requests/chunks waiting behind the currently
        executing prefill chunk (``0`` when idle or only one single-chunk request is running).
        """
        pool_tickets = [t for t in self._active.values() if t.pool_id == pool_id]
        inflight = len(pool_tickets)
        if inflight == 0:
            return 0, 0, 0
        prefill_chunks = sum(
            len(t.remaining_prefill_chunks)
            for t in pool_tickets
            if not t.in_decode and t.remaining_prefill_chunks
        )
        queue_depth = max(0, prefill_chunks - 1) if prefill_chunks > 0 else 0
        active_tokens = sum(t.prompt_tokens + t.decode_tokens_generated for t in pool_tickets)
        return inflight, queue_depth, active_tokens

    def occupancy_snapshot(self) -> SchedulerOccupancy:
        """Return live micro-batch occupancy metrics."""
        active_prefill = sum(1 for t in self._active.values() if not t.in_decode)
        active_decode = sum(1 for t in self._active.values() if t.in_decode)
        pending_chunks = sum(len(t.remaining_prefill_chunks) for t in self._active.values())
        active_total = len(self._active)
        return SchedulerOccupancy(
            active_microbatches=active_total,
            active_prefill_requests=active_prefill,
            active_decode_slots=active_decode,
            pending_prefill_chunks=pending_chunks,
            max_concurrent_slots=self.max_concurrent_slots,
            configured_min_microbatches=self.min_microbatches,
            pp_degree=self.pp_degree,
            pipeline_saturated=active_total >= self.min_microbatches,
            draining=self._draining,
            total_admitted=self._total_admitted,
            total_completed=self._total_completed,
            total_rejected_draining=self._total_rejected_draining,
        )
