# SPDX-License-Identifier: Apache-2.0
"""Telemetry, Spot Lifecycle FSM, Economics Metering, and Dashboard DTO contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from nki_box.contracts.placement import PlacementPlan, PPTransportKind, StaticMailboxBucket


class SpotState(StrEnum):
    WARM_SPOT = "WARM_SPOT"
    DRAINING_2MIN = "DRAINING_2MIN"
    OVERFLOW_ACTIVE = "OVERFLOW_ACTIVE"
    BOOTING_REPLACEMENT = "BOOTING_REPLACEMENT"
    HYDRATING_NEFF = "HYDRATING_NEFF"
    SIMULATION = "SIMULATION"


def _default_lnc_util() -> list[float | None]:
    return [None, None, None, None]


class ChipTelemetry(BaseModel):
    """Per-chip telemetry frame. None means unmeasured (Rule 0 — never fabricated)."""

    chip_id: int = Field(ge=0, le=15)
    row: int = Field(ge=0, le=3)
    col: int = Field(ge=0, le=3)
    pool_id: str | None = None
    stage_id: int | None = None
    lnc_utilization_pct: list[float | None] = Field(default_factory=_default_lnc_util)
    hbm_used_gib: float | None = None
    hbm_total_gib: float = 96.0
    temp_celsius: float | None = None
    neuronlink_errors: int | None = None
    kernel_engine: Literal["nki-native", "nkilib", "torchneuron-fallback", "cpu-sim"] = "cpu-sim"
    neff_sha256_prefix: str | None = None


class CPUPluginMetric(BaseModel):
    name: str
    enabled: bool
    p50_ms: float | None = None
    p95_ms: float | None = None
    requests_checked: int = 0
    requests_blocked: int = 0


class HostHubTelemetry(BaseModel):
    vcpus_total: int = 192
    ddr5_total_gib: float = 2048.0
    hbm_used_gib: float = 0.0
    active_microbatches: int | None = None
    configured_min_microbatches: int = 5
    interstage_transport: PPTransportKind = PPTransportKind.POSIX_SHM_STAGE_WORKERS
    active_mailbox_bucket: StaticMailboxBucket | None = None
    shm_hop_latency_us: float | None = None
    host_kv_offload_used_gib: float | None = None
    plugins: list[CPUPluginMetric] = Field(default_factory=list)


class HydrationProgress(BaseModel):
    active: bool = False
    neff_pct: float | None = None
    weights_pct: float | None = None
    hydrated_gib: float | None = None
    total_gib: float | None = None
    measured_mib_s: float | None = None


class EconomicsSnapshot(BaseModel):
    """Rule-0 grounded economics snapshot. Unmeasured fields stay None until real traffic flows."""

    spot_hourly_rate_usd: float | None = None
    availability_zone: str | None = None
    measured_tok_s_total: float | None = None
    measured_tok_s_output: float | None = None
    effective_usd_per_1m_output: float | None = None
    effective_usd_per_1m_total: float | None = None
    utilization_duty_cycle_pct: float | None = None
    overhead_tax_pct: float | None = None
    overflow_token_ratio_pct: float | None = None
    overflow_spend_last_min_usd: float = 0.0
    overflow_cap_per_min_usd: float = 5.0
    overflow_spend_session_usd: float = 0.0
    pool_hourly_shares_usd: dict[str, float] = Field(default_factory=dict)


class SliceSummary(BaseModel):
    slice_id: str
    pool_id: str
    model_id: str
    tp: int
    pp: int
    dp: int
    chips: list[int]
    lnc_share_pct: float
    kernel_engine: Literal["nki-native", "nkilib", "torchneuron-fallback", "cpu-sim"]
    nki_ops: int = 0
    fallback_ops: int = 0


class TopologyResponse(BaseModel):
    mode: Literal["silicon", "sim"]
    instance_type: str
    plan: PlacementPlan
    slices: list[SliceSummary]


class TelemetryFrame(BaseModel):
    timestamp_utc: str
    mode: Literal["silicon", "sim"]
    spot_state: SpotState
    instance_id: str | None = None
    drain_seconds_remaining: int | None = None
    in_flight_requests: int = 0
    ttft_p50_ms: float | None = None
    ttft_p90_ms: float | None = None
    tpot_p50_ms: float | None = None
    backend_request_counts: dict[str, int] = Field(default_factory=dict)
    chips: list[ChipTelemetry] = Field(default_factory=list)
    host_hub: HostHubTelemetry = Field(default_factory=HostHubTelemetry)
    hydration: HydrationProgress = Field(default_factory=HydrationProgress)
    economics: EconomicsSnapshot = Field(default_factory=EconomicsSnapshot)
    recent_events: list[dict[str, str]] = Field(default_factory=list)
