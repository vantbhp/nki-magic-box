# SPDX-License-Identifier: Apache-2.0
"""Isolated multi-process PP Stage Workers streaming micro-batches over POSIX SHM SPSC rings."""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nki_box.kernels.comm.shm_ring import (
    SENTINEL_MICROBATCH_ID,
    PosixShmSpscRing,
    generate_shm_name,
    verify_shm_segments_cleaned,
)


def apply_stage_transform(tensor: NDArray[np.float32], stage_id: int) -> NDArray[np.float32]:
    """Deterministic, order-sensitive stage forward step for multi-stage pipeline verification.

    Because affine maps `x -> a_s * x + b_s` with distinct `(a_s, b_s)` do not commute,
    final outputs mathematically prove all stages `0 -> 1 -> ... -> P-1` executed in exact order.
    """
    gain = np.float32(1.0 + 0.05 * (stage_id + 1))
    bias = np.float32(0.25 * (stage_id + 1))
    return np.asarray(tensor * gain + bias, dtype=np.float32)


def reference_stage_pipeline(
    tensor: NDArray[np.float32],
    *,
    pp_degree: int = 5,
) -> NDArray[np.float32]:
    """Sequential golden reference equivalent to traversing stages `0 .. pp_degree-1`."""
    cur = np.asarray(tensor, dtype=np.float32)
    for stage_id in range(pp_degree):
        cur = apply_stage_transform(cur, stage_id)
    return cur


def _stage_worker_entrypoint(
    stage_id: int,
    in_ring_name: str,
    out_ring_name: str,
    timeout_s: float,
) -> None:
    """Isolated OS process worker loop: pop from `in_ring`, run stage step, push to `out_ring`."""
    in_ring = PosixShmSpscRing.attach(in_ring_name)
    out_ring = PosixShmSpscRing.attach(out_ring_name)
    try:
        while True:
            is_sentinel = False
            transformed: NDArray[np.float32] | None = None
            microbatch_id = 0
            valid_tokens = 0
            with in_ring.pop_zero_copy(timeout_s=timeout_s) as (meta, view):
                if meta.microbatch_id == SENTINEL_MICROBATCH_ID:
                    is_sentinel = True
                else:
                    if meta.stage_dst != stage_id:
                        raise RuntimeError(
                            f"Stage {stage_id} received misrouted frame for stage_dst={meta.stage_dst}"
                        )
                    transformed = apply_stage_transform(
                        np.asarray(view, dtype=np.float32), stage_id=stage_id
                    )
                    microbatch_id = meta.microbatch_id
                    valid_tokens = meta.valid_tokens
                del view
            if is_sentinel:
                out_ring.push_sentinel(
                    stage_src=stage_id,
                    stage_dst=stage_id + 1,
                    timeout_s=timeout_s,
                )
                break
            assert transformed is not None
            # Push outside the input zero-copy slot context so upstream slot frees immediately
            out_ring.push_array(
                transformed,
                microbatch_id=microbatch_id,
                stage_src=stage_id,
                stage_dst=stage_id + 1,
                valid_tokens=valid_tokens,
                timeout_s=timeout_s,
            )
    finally:
        in_ring.close()
        out_ring.close()


@dataclass(frozen=True, slots=True)
class PipelineMicrobatchOutput:
    """Single completed micro-batch emitted from the final PP stage."""

    microbatch_id: int
    valid_tokens: int
    final_stage_src: int
    tensor: NDArray[np.float32]
    egress_hop_latency_us: float


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    """End-to-end execution result and measured POSIX SHM telemetry for a multi-stage run."""

    pp_degree: int
    num_microbatches: int
    outputs: tuple[PipelineMicrobatchOutput, ...]
    total_elapsed_ms: float
    mean_egress_hop_latency_us: float
    shm_segment_names: tuple[str, ...]
    leaked_shm_segments: tuple[str, ...]


class MultiStageShmPipeline:
    """Coordinator for isolated `pp_degree`-stage worker processes connected by POSIX SHM rings."""

    def __init__(
        self,
        *,
        pp_degree: int = 5,
        ring_capacity: int = 16,
        slot_bytes: int = 256 * 1024,
        worker_timeout_s: float = 15.0,
    ) -> None:
        if pp_degree < 1:
            raise ValueError(f"pp_degree must be >= 1, got {pp_degree}")
        self.pp_degree = pp_degree
        self.ring_capacity = ring_capacity
        self.slot_bytes = slot_bytes
        self.worker_timeout_s = worker_timeout_s

    def run_microbatches(
        self,
        microbatches: list[NDArray[np.float32]],
        *,
        valid_tokens_list: list[int] | None = None,
    ) -> PipelineRunResult:
        """Spawn `pp_degree` isolated worker processes, stream all `M` micro-batches, and unlink SHM."""
        if not microbatches:
            raise ValueError("microbatches list must not be empty.")
        if valid_tokens_list is not None and len(valid_tokens_list) != len(microbatches):
            raise ValueError("valid_tokens_list length must match microbatches length.")

        max_payload = max(np.ascontiguousarray(mb).nbytes for mb in microbatches)
        effective_slot_bytes = max(self.slot_bytes, max_payload)

        # Create pp_degree + 1 POSIX SHM rings: ring[0] (ingress) .. ring[pp_degree] (egress)
        rings: list[PosixShmSpscRing] = []
        ring_names: list[str] = []
        ctx = mp.get_context("spawn")
        workers: list[Any] = []

        t_start = time.perf_counter()
        try:
            for idx in range(self.pp_degree + 1):
                ring = PosixShmSpscRing.create(
                    capacity=self.ring_capacity,
                    slot_bytes=effective_slot_bytes,
                    name=generate_shm_name(f"nkis{idx}"),
                )
                rings.append(ring)
                ring_names.append(ring.name)

            for stage_id in range(self.pp_degree):
                proc = ctx.Process(
                    target=_stage_worker_entrypoint,
                    args=(
                        stage_id,
                        rings[stage_id].name,
                        rings[stage_id + 1].name,
                        self.worker_timeout_s,
                    ),
                    name=f"nki-box-stage-{stage_id}",
                )
                proc.start()
                workers.append(proc)

            ingress_ring = rings[0]
            egress_ring = rings[-1]
            producer_error: list[BaseException] = []

            def _feed_ingress() -> None:
                try:
                    for mb_id, tensor in enumerate(microbatches):
                        arr = np.ascontiguousarray(tensor, dtype=np.float32)
                        valid_toks = (
                            valid_tokens_list[mb_id]
                            if valid_tokens_list is not None
                            else int(arr.shape[0])
                        )
                        ingress_ring.push_array(
                            arr,
                            microbatch_id=mb_id,
                            stage_src=0,
                            stage_dst=0,
                            valid_tokens=valid_toks,
                            timeout_s=self.worker_timeout_s,
                        )
                    ingress_ring.push_sentinel(
                        stage_src=0,
                        stage_dst=0,
                        timeout_s=self.worker_timeout_s,
                    )
                except BaseException as exc:  # pragma: no cover - defensive propagation
                    producer_error.append(exc)

            feeder = threading.Thread(target=_feed_ingress, daemon=True)
            feeder.start()

            collected: list[PipelineMicrobatchOutput] = []
            while True:
                meta, arr = egress_ring.pop_array(timeout_s=self.worker_timeout_s)
                now_ns = time.monotonic_ns()
                if meta.microbatch_id == SENTINEL_MICROBATCH_ID:
                    break
                hop_us = max(0.0, (now_ns - meta.timestamp_ns) / 1000.0)
                collected.append(
                    PipelineMicrobatchOutput(
                        microbatch_id=meta.microbatch_id,
                        valid_tokens=meta.valid_tokens,
                        final_stage_src=meta.stage_src,
                        tensor=np.asarray(arr, dtype=np.float32),
                        egress_hop_latency_us=hop_us,
                    )
                )

            feeder.join(timeout=self.worker_timeout_s)
            if producer_error:
                raise producer_error[0]

            for proc in workers:
                proc.join(timeout=self.worker_timeout_s)
                if proc.exitcode != 0:
                    raise RuntimeError(
                        f"Stage worker process '{proc.name}' exited with code {proc.exitcode}."
                    )
        finally:
            for proc in workers:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
            for ring in rings:
                ring.close_and_unlink()

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        leaked = tuple(verify_shm_segments_cleaned(ring_names))
        mean_hop_us = (
            sum(o.egress_hop_latency_us for o in collected) / len(collected) if collected else 0.0
        )

        return PipelineRunResult(
            pp_degree=self.pp_degree,
            num_microbatches=len(microbatches),
            outputs=tuple(collected),
            total_elapsed_ms=elapsed_ms,
            mean_egress_hop_latency_us=mean_hop_us,
            shm_segment_names=tuple(ring_names),
            leaked_shm_segments=leaked,
        )
