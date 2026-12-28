# SPDX-License-Identifier: Apache-2.0
"""Layer 3A External Control Plane Telemetry Hub (GET /v1/telemetry & WS /v1/telemetry/ws)."""

from __future__ import annotations

import asyncio
import math
from collections import Counter, deque
from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from core.budget_guard import FlappingCircuitBreaker, OverflowBudgetGuard
from core.state_machine import SpotStateMachine
from nki_box.contracts.telemetry import (
    EconomicsSnapshot,
    HostHubTelemetry,
    HydrationProgress,
    SpotState,
    TelemetryFrame,
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _percentile(samples: deque[float], pct: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 4)


class ControlPlaneTelemetryHub:
    """Rule-0 grounded telemetry aggregator for the External Control Plane."""

    def __init__(
        self,
        *,
        fsm: SpotStateMachine,
        budget_guard: OverflowBudgetGuard,
        flapping_breaker: FlappingCircuitBreaker,
        mode: Literal["silicon", "sim"] = "sim",
    ) -> None:
        self.fsm = fsm
        self.budget_guard = budget_guard
        self.flapping_breaker = flapping_breaker
        self.mode: Literal["silicon", "sim"] = mode
        self.hydration = HydrationProgress(active=False)

        self.in_flight_primary: int = 0
        self.in_flight_overflow: int = 0
        self._ttft_ms: deque[float] = deque(maxlen=512)
        self._tpot_ms: deque[float] = deque(maxlen=512)
        self._backend_counts: Counter[str] = Counter()

    @property
    def total_in_flight(self) -> int:
        return self.in_flight_primary + self.in_flight_overflow

    def record_completion(
        self,
        *,
        backend: str,
        ttft_ms: float | None = None,
        tpot_ms: float | None = None,
    ) -> None:
        self._backend_counts[backend] += 1
        if ttft_ms is not None and ttft_ms >= 0.0:
            self._ttft_ms.append(ttft_ms)
        if tpot_ms is not None and tpot_ms >= 0.0:
            self._tpot_ms.append(tpot_ms)

    def build_frame(self) -> TelemetryFrame:
        state = self.fsm.state
        resolved_mode: Literal["silicon", "sim"] = (
            "sim" if state == SpotState.SIMULATION else self.mode
        )
        economics = EconomicsSnapshot(
            spot_hourly_rate_usd=None,
            availability_zone=None,
            measured_tok_s_total=None,
            measured_tok_s_output=None,
            effective_usd_per_1m_output=None,
            effective_usd_per_1m_total=None,
            utilization_duty_cycle_pct=None,
            overhead_tax_pct=None,
            overflow_token_ratio_pct=None,
            overflow_spend_last_min_usd=self.budget_guard.spend_last_min_usd(),
            overflow_cap_per_min_usd=self.budget_guard.cap_usd_per_min,
            overflow_spend_session_usd=self.budget_guard.spend_session_usd,
            pool_hourly_shares_usd={},
        )
        return TelemetryFrame(
            timestamp_utc=_utc_now_iso(),
            mode=resolved_mode,
            spot_state=state,
            instance_id=self.fsm.instance_id,
            drain_seconds_remaining=self.fsm.drain_seconds_remaining(),
            in_flight_requests=self.total_in_flight,
            ttft_p50_ms=_percentile(self._ttft_ms, 50.0),
            ttft_p90_ms=_percentile(self._ttft_ms, 90.0),
            tpot_p50_ms=_percentile(self._tpot_ms, 50.0),
            backend_request_counts=dict(self._backend_counts),
            chips=[],
            host_hub=HostHubTelemetry(),
            hydration=self.hydration,
            economics=economics,
            recent_events=self.fsm.events,
        )


def create_cp_telemetry_router(
    hub: ControlPlaneTelemetryHub,
    *,
    ws_interval_sec: float = 1.0,
) -> APIRouter:
    router = APIRouter(tags=["control-plane-telemetry"])

    @router.get("/v1/telemetry", response_model=TelemetryFrame)
    async def get_telemetry() -> TelemetryFrame:
        return hub.build_frame()

    @router.websocket("/v1/telemetry/ws")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                frame = hub.build_frame()
                await websocket.send_json(frame.model_dump(mode="json"))
                await asyncio.sleep(ws_interval_sec)
        except WebSocketDisconnect:
            return

    return router
