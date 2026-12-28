# SPDX-License-Identifier: Apache-2.0
"""Async SSE framing with non-destructive 15s keepalives and X-NKI-* transparency headers."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from dataclasses import dataclass

from nki_box.contracts.telemetry import SpotState

OPENAI_KEEPALIVE_FRAME = ": keepalive\n\n"
ANTHROPIC_PING_FRAME = 'event: ping\ndata: {"type": "ping"}\n\n'


@dataclass(frozen=True)
class TransparencyHeaders:
    """Mandatory transparency headers attached to every Gateway and Control Plane response."""

    request_id: str
    backend: str
    spot_state: SpotState
    pool_id: str
    transport: str
    kernel_engine: str
    failover_reason: str = "none"

    def to_dict(self) -> dict[str, str]:
        return {
            "X-NKI-Request-Id": self.request_id,
            "X-NKI-Backend": self.backend,
            "X-NKI-Spot-State": self.spot_state.value,
            "X-NKI-Pool-Id": self.pool_id,
            "X-NKI-Transport": self.transport,
            "X-NKI-Kernel-Engine": self.kernel_engine,
            "X-NKI-Failover-Reason": self.failover_reason,
        }


def format_sse_event(data: str, event: str | None = None) -> str:
    """Format a single SSE frame with optional event name."""
    lines: list[str] = []
    if event is not None:
        lines.append(f"event: {event}")
    for line in data.splitlines() or [""]:
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


async def with_sse_keepalive(
    source: AsyncIterator[str],
    *,
    keepalive_interval_sec: float = 15.0,
    keepalive_frame: str = OPENAI_KEEPALIVE_FRAME,
) -> AsyncIterator[str]:
    """Yield SSE frames from ``source``, emitting keepalive frames without canceling producer.

    Uses ``asyncio.wait`` on a persistent ``anext`` task so a keepalive timeout never cancels
    or corrupts an active upstream generation coroutine.
    """
    iterator = source.__aiter__()
    async def _next_frame() -> str:
        return await iterator.__anext__()

    pending: asyncio.Task[str] | None = None
    try:
        while True:
            if pending is None:
                pending = asyncio.create_task(_next_frame())
            done, _ = await asyncio.wait({pending}, timeout=keepalive_interval_sec)
            if not done:
                yield keepalive_frame
                continue
            finished = pending
            pending = None
            try:
                frame = finished.result()
            except StopAsyncIteration:
                break
            yield frame
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration):
                await pending
