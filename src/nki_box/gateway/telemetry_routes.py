# SPDX-License-Identifier: Apache-2.0
"""Gateway Telemetry & Topology routes (GET /v1/topology, GET /v1/telemetry, WS /v1/telemetry/ws)."""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter, deque
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from nki_box.contracts.hardware import HardwareProfile, load_hardware_profile
from nki_box.contracts.ir import StackConfig
from nki_box.contracts.placement import PlacementPlan
from nki_box.contracts.telemetry import (
    ChipTelemetry,
    CPUPluginMetric,
    EconomicsSnapshot,
    HostHubTelemetry,
    HydrationProgress,
    SliceSummary,
    SpotState,
    TelemetryFrame,
    TopologyResponse,
)
from nki_box.host_hub.pipeline_scheduler import MicroBatchPipelineScheduler
from nki_box.host_hub.transport import InterStageTransportSelector


def _percentile(samples: deque[float], pct: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 4)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class GatewayTelemetryState:
    """Rule-0 grounded telemetry state for the In-Node Gateway.

    All unmeasured hardware and throughput fields remain ``None`` until real measurements arrive.
    """

    def __init__(
        self,
        *,
        stack: StackConfig,
        plan: PlacementPlan,
        slices: list[SliceSummary],
        mode: Literal["silicon", "sim"],
        scheduler: MicroBatchPipelineScheduler,
        transport: InterStageTransportSelector,
        plugin_metrics_provider: Callable[[], list[CPUPluginMetric]],
        chip_telemetry_provider: Callable[[PlacementPlan, Literal["silicon", "sim"]], list[ChipTelemetry]]
        | None = None,
        hardware_profile: HardwareProfile | None = None,
        instance_id: str | None = None,
    ) -> None:
        self.stack = stack
        self.plan = plan
        self.slices = list(slices)
        self.mode: Literal["silicon", "sim"] = mode
        self.scheduler = scheduler
        self.transport = transport
        self._plugin_metrics_provider = plugin_metrics_provider
        self._chip_telemetry_provider = chip_telemetry_provider
        self.hardware_profile: HardwareProfile = (
            hardware_profile
            if hardware_profile is not None
            else load_hardware_profile(stack.hardware.instance_type)
        )
        self.instance_id = instance_id

        self.spot_state: SpotState = (
            SpotState.SIMULATION if mode == "sim" else SpotState.WARM_SPOT
        )
        self._drain_deadline_monotonic: float | None = None
        self.hydration = HydrationProgress(active=False)

        self._ttft_ms: deque[float] = deque(maxlen=512)
        self._tpot_ms: deque[float] = deque(maxlen=512)
        self._backend_counts: Counter[str] = Counter()
        self._recent_events: deque[dict[str, str]] = deque(maxlen=64)

        self._spot_hourly_rate_usd: float | None = (
            stack.hardware.spot_price_override_usd_hr
            if stack.hardware.spot_price_source == "override"
            else None
        )
        self._availability_zone: str | None = None
        self._overflow_spend_session_usd: float = 0.0
        if mode == "sim":
            self.record_event(
                "simulation_dry_run_active",
                "[SIMULATION / GATE-1 CPU DRY-RUN] CPU dry-run active; all silicon metrics remain unmeasured (null).",
            )

    def record_event(self, event_type: str, detail: str) -> None:
        self._recent_events.append(
            {
                "timestamp_utc": _utc_now_iso(),
                "event": event_type,
                "detail": detail,
            }
        )

    def set_draining(self, drain_timeout_sec: int) -> None:
        self.spot_state = SpotState.DRAINING_2MIN
        self._drain_deadline_monotonic = time.monotonic() + float(drain_timeout_sec)
        self.record_event("spot_drain_started", f"drain_timeout_sec={drain_timeout_sec}")

    def clear_draining(self) -> None:
        self.spot_state = SpotState.SIMULATION if self.mode == "sim" else SpotState.WARM_SPOT
        self._drain_deadline_monotonic = None
        self.record_event("spot_drain_cleared", f"spot_state={self.spot_state.value}")

    def drain_seconds_remaining(self) -> int | None:
        if self.spot_state != SpotState.DRAINING_2MIN or self._drain_deadline_monotonic is None:
            return None
        remaining = self._drain_deadline_monotonic - time.monotonic()
        return max(0, int(math.ceil(remaining)))

    def record_request_latency(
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

    def _default_chip_telemetry(self) -> list[ChipTelemetry]:
        """Build per-chip frames adhering strictly to Rule 0 (None for all unmeasured sensors)."""
        chip_map: dict[int, tuple[str | None, int | None, Literal["nki-native", "nkilib", "torchneuron-fallback", "cpu-sim"]]] = {}
        slice_engine_by_pool = {s.pool_id: s.kernel_engine for s in self.slices}

        for slc in self.plan.slices:
            engine = slice_engine_by_pool.get(
                slc.pool_id,
                "cpu-sim" if self.mode == "sim" else "nki-native",
            )
            for stage in slc.stages:
                stage_label = stage.stage_id if slc.pp_degree > 1 else None
                for coord in stage.chips:
                    chip_map[coord.chip_id] = (slc.pool_id, stage_label, engine)

        torus_cols = max(1, self.hardware_profile.torus_cols)
        lncs_per_chip = max(1, self.plan.total_lncs // max(1, self.plan.total_chips))
        frames: list[ChipTelemetry] = []
        for chip_id in range(self.plan.total_chips):
            row = chip_id // torus_cols
            col = chip_id % torus_cols
            pool_id, stage_id, engine = chip_map.get(
                chip_id,
                (None, None, "cpu-sim" if self.mode == "sim" else "nki-native"),
            )
            frames.append(
                ChipTelemetry(
                    chip_id=chip_id,
                    row=row,
                    col=col,
                    pool_id=pool_id,
                    stage_id=stage_id,
                    lnc_utilization_pct=[None] * lncs_per_chip,
                    hbm_used_gib=None,
                    hbm_total_gib=self.hardware_profile.hbm_gib_per_chip,
                    temp_celsius=None,
                    neuronlink_errors=None,
                    kernel_engine="cpu-sim" if self.mode == "sim" else engine,
                    neff_sha256_prefix=None,
                )
            )
        return frames

    def build_topology_response(self) -> TopologyResponse:
        return TopologyResponse(
            mode=self.mode,
            instance_type=self.stack.hardware.instance_type,
            plan=self.plan,
            slices=self.slices,
        )

    def build_telemetry_frame(self) -> TelemetryFrame:
        chips = (
            self._chip_telemetry_provider(self.plan, self.mode)
            if self._chip_telemetry_provider is not None
            else self._default_chip_telemetry()
        )
        occ = self.scheduler.occupancy_snapshot()

        pool_shares: dict[str, float] = {}
        if self._spot_hourly_rate_usd is not None:
            for slc in self.plan.slices:
                pool_shares[slc.pool_id] = round(
                    self._spot_hourly_rate_usd * slc.lnc_share_ratio,
                    4,
                )

        host_hub_telemetry = HostHubTelemetry(
            vcpus_total=self.hardware_profile.host_vcpus,
            ddr5_total_gib=self.hardware_profile.host_ram_gib,
            hbm_used_gib=0.0,
            active_microbatches=occ.active_microbatches,
            configured_min_microbatches=occ.configured_min_microbatches,
            interstage_transport=self.transport.active_transport,
            active_mailbox_bucket=self.transport.active_mailbox_bucket,
            shm_hop_latency_us=self.transport.median_hop_latency_us(),
            host_kv_offload_used_gib=None,
            plugins=self._plugin_metrics_provider(),
        )

        economics = EconomicsSnapshot(
            spot_hourly_rate_usd=self._spot_hourly_rate_usd,
            availability_zone=self._availability_zone,
            measured_tok_s_total=None,
            measured_tok_s_output=None,
            effective_usd_per_1m_output=None,
            effective_usd_per_1m_total=None,
            utilization_duty_cycle_pct=None,
            overhead_tax_pct=None,
            overflow_token_ratio_pct=None,
            overflow_spend_last_min_usd=0.0,
            overflow_cap_per_min_usd=self.stack.overflow.budget_cap_usd_per_min,
            overflow_spend_session_usd=self._overflow_spend_session_usd,
            pool_hourly_shares_usd=pool_shares,
        )

        return TelemetryFrame(
            timestamp_utc=_utc_now_iso(),
            mode=self.mode,
            spot_state=self.spot_state,
            instance_id=self.instance_id,
            drain_seconds_remaining=self.drain_seconds_remaining(),
            in_flight_requests=occ.active_microbatches,
            ttft_p50_ms=None if self.mode == "sim" else _percentile(self._ttft_ms, 50.0),
            ttft_p90_ms=None if self.mode == "sim" else _percentile(self._ttft_ms, 90.0),
            tpot_p50_ms=None if self.mode == "sim" else _percentile(self._tpot_ms, 50.0),
            backend_request_counts=dict(self._backend_counts),
            chips=chips,
            host_hub=host_hub_telemetry,
            hydration=self.hydration,
            economics=economics,
            recent_events=list(self._recent_events),
        )


def create_telemetry_router(
    state: GatewayTelemetryState,
    *,
    ws_interval_sec: float = 1.0,
) -> APIRouter:
    """Create FastAPI router exposing /v1/topology, /v1/telemetry, and WS /v1/telemetry/ws."""
    router = APIRouter(tags=["telemetry"])

    @router.get("/v1/topology", response_model=TopologyResponse)
    async def get_topology() -> TopologyResponse:
        return state.build_topology_response()

    @router.get("/v1/telemetry", response_model=TelemetryFrame)
    async def get_telemetry() -> TelemetryFrame:
        return state.build_telemetry_frame()

    @router.websocket("/v1/telemetry/ws")
    async def telemetry_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                frame = state.build_telemetry_frame()
                await websocket.send_json(frame.model_dump(mode="json"))
                await asyncio.sleep(ws_interval_sec)
        except WebSocketDisconnect:
            return

    return router
