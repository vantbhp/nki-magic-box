# SPDX-License-Identifier: Apache-2.0
"""Spot 6-State FSM, HMAC Anti-Replay, Budget Guard, Flapping Breaker, Cascade, and Agent tests."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CP_SRC = str(REPO_ROOT / "control_plane" / "src")
if CP_SRC not in sys.path:
    sys.path.insert(0, CP_SRC)

from core.budget_guard import FlappingCircuitBreaker, OverflowBudgetGuard  # noqa: E402
from core.circuit_breaker import CircuitState, OverflowCascade, ProviderCircuitBreaker  # noqa: E402
from core.overflow_adapters import DeterministicOverflowAdapter  # noqa: E402
from core.router import create_control_plane_app  # noqa: E402
from core.state_machine import (  # noqa: E402
    SpotStateMachine,
    WebhookAuthError,
    WebhookVerifier,
    compute_webhook_signature,
)
from nki_box.agent.heartbeat import HeartbeatSender, build_heartbeat  # noqa: E402
from nki_box.agent.neuron_telemetry import NeuronTelemetryCollector  # noqa: E402
from nki_box.agent.spot_watcher import SpotWatcher  # noqa: E402
from nki_box.contracts.hardware import load_hardware_profile  # noqa: E402
from nki_box.contracts.ir import StackConfig  # noqa: E402
from nki_box.contracts.telemetry import SpotState  # noqa: E402
from nki_box.gateway.app import _fallback_build_plan_from_stack  # noqa: E402

STACKS_DIR = REPO_ROOT / "configs" / "stacks"


def _canonical_stack() -> StackConfig:
    raw = yaml.safe_load((STACKS_DIR / "canonical_10_4_2.yaml").read_text(encoding="utf-8"))
    return StackConfig.model_validate(raw)


def test_spot_fsm_all_six_states_and_3_missed_heartbeats() -> None:
    fsm = SpotStateMachine(
        initial_state=SpotState.WARM_SPOT,
        instance_id="i-trn2-a",
        drain_timeout_sec=90,
        heartbeat_interval_sec=5,
    )
    assert fsm.state == SpotState.WARM_SPOT
    assert fsm.should_route_new_to_primary() is True

    # Step 1: IMDSv2 termination -> DRAINING_2MIN
    t0 = 1000.0
    res = fsm.on_spot_signal(signal_type="spot_termination", instance_id="i-trn2-a", now_monotonic=t0)
    assert res.current_state == SpotState.DRAINING_2MIN
    assert fsm.should_route_new_to_primary() is False
    assert fsm.allows_inflight_drain_on_primary() is True
    assert fsm.drain_seconds_remaining(now_monotonic=t0 + 10.0) == 80

    # Still draining while in_flight > 0 before deadline
    still = fsm.check_drain_completion(in_flight_requests=3, now_monotonic=t0 + 20.0)
    assert still.current_state == SpotState.DRAINING_2MIN

    # Step 2: Drain reaches 0 -> OVERFLOW_ACTIVE
    drained = fsm.check_drain_completion(in_flight_requests=0, now_monotonic=t0 + 35.0)
    assert drained.current_state == SpotState.OVERFLOW_ACTIVE
    assert fsm.allows_inflight_drain_on_primary() is False

    # Step 3: Replacement boots -> hydrates NEFF -> READY switchback to WARM_SPOT
    boot = fsm.on_replacement_booting("i-trn2-b")
    assert boot.current_state == SpotState.BOOTING_REPLACEMENT
    hyd = fsm.on_replacement_hydrating("i-trn2-b")
    assert hyd.current_state == SpotState.HYDRATING_NEFF
    ready = fsm.on_replacement_ready("i-trn2-b")
    assert ready.current_state == SpotState.WARM_SPOT
    assert fsm.instance_id == "i-trn2-b"

    # 3 missed heartbeats (15s at 5s interval) triggers automatic failover to OVERFLOW_ACTIVE
    fsm.record_heartbeat(instance_id="i-trn2-b", in_flight_requests=1, ready=True, now_monotonic=2000.0)
    assert fsm.check_heartbeat_timeout(now_monotonic=2010.0).current_state == SpotState.WARM_SPOT
    auto_fail = fsm.check_heartbeat_timeout(now_monotonic=2015.0)
    assert auto_fail.current_state == SpotState.OVERFLOW_ACTIVE
    assert auto_fail.reason == "missed_3_heartbeats"

    # 6th state: SIMULATION
    sim = fsm.enter_simulation()
    assert sim.current_state == SpotState.SIMULATION
    assert len(fsm.events) >= 7


def test_webhook_hmac_verifier_anti_replay_and_tamper_rejection() -> None:
    secret = "test-hmac-worker-secret"
    verifier = WebhookVerifier(secret, max_skew_sec=60)
    payload = b'{"signal_type":"spot_termination","instance_id":"i-trn2-a"}'
    now = 1_750_000_000
    sig = compute_webhook_signature(payload, now, secret)

    # 1. Valid signature accepted
    assert verifier.verify(
        payload_bytes=payload,
        timestamp_header=str(now),
        signature_header=sig,
        now_unix=now + 2,
    ) == now

    # 2. Exact replay rejected!
    with pytest.raises(WebhookAuthError, match="Replayed"):
        verifier.verify(
            payload_bytes=payload,
            timestamp_header=str(now),
            signature_header=sig,
            now_unix=now + 3,
        )

    # 3. Tampered payload rejected!
    with pytest.raises(WebhookAuthError, match="Invalid HMAC"):
        verifier.verify(
            payload_bytes=payload + b" ",
            timestamp_header=str(now + 1),
            signature_header=sig,
            now_unix=now + 3,
        )

    # 4. Stale timestamp beyond skew window rejected!
    old_ts = now - 500
    old_sig = compute_webhook_signature(payload, old_ts, secret)
    with pytest.raises(WebhookAuthError, match="skew"):
        verifier.verify(
            payload_bytes=payload,
            timestamp_header=str(old_ts),
            signature_header=old_sig,
            now_unix=now,
        )


def test_budget_guard_80pct_warning_100pct_429_and_flapping_breaker() -> None:
    guard = OverflowBudgetGuard(cap_usd_per_min=5.0, cap_usd_per_day=10.0, warning_ratio=0.80)

    # Below 80% -> ok, no warning
    d1 = guard.check_and_record(3.0, now=100.0)
    assert d1.allowed is True and d1.warning is False and d1.http_status == 200

    # At 80% ($4.0 / $5.0) -> allowed with warning
    d2 = guard.check_and_record(1.0, now=105.0)
    assert d2.allowed is True and d2.warning is True and d2.reason == "budget_warning_80pct"

    # Exceeds 1-min cap ($5.0) -> HTTP 429 hard block!
    d3 = guard.check_and_record(1.5, now=110.0)
    assert d3.allowed is False and d3.http_status == 429 and d3.reason == "budget_cap_per_min_exceeded"

    # After 61s, 1-min window resets -> can spend more, until daily $10 cap hits 429!
    d4 = guard.check_and_record(4.5, now=170.0)
    assert d4.allowed is True
    d5 = guard.check_and_record(2.0, now=240.0)  # $4.0 + $4.5 + $2.0 = $10.5 > $10 daily cap
    assert d5.allowed is False and d5.http_status == 429 and d5.reason == "budget_cap_per_day_exceeded"

    # Flapping Circuit Breaker: >= 3 reclaims in 60 min trips and halts relaunch storm
    flap = FlappingCircuitBreaker(max_reclaims=3, window_sec=3600.0)
    assert flap.record_reclaim(now=1000.0) is False
    assert flap.record_reclaim(now=2000.0) is False
    assert flap.can_launch_replacement(now=2500.0) is True
    assert flap.record_reclaim(now=3000.0) is True
    assert flap.can_launch_replacement(now=3100.0) is False
    # After first reclaim rolls off the 60-min window (1000 + 3601 = 4601) -> recovers
    assert flap.can_launch_replacement(now=4605.0) is True


@pytest.mark.asyncio
async def test_circuit_breaker_and_bedrock_to_openrouter_to_503_cascade() -> None:
    # Unit test 3-state ProviderCircuitBreaker
    brk = ProviderCircuitBreaker("bedrock", failure_threshold=2, recovery_timeout_sec=30.0)
    assert brk.state(now=10.0) == CircuitState.CLOSED
    brk.record_failure(now=10.0)
    assert brk.state(now=11.0) == CircuitState.CLOSED
    brk.record_failure(now=12.0)
    assert brk.state(now=13.0) == CircuitState.OPEN
    assert brk.allow_request(now=20.0) is False
    assert brk.state(now=45.0) == CircuitState.HALF_OPEN
    brk.record_success()
    assert brk.state(now=46.0) == CircuitState.CLOSED

    # Control Plane integration: bedrock fails -> openrouter succeeds -> both fail -> 503
    stack = _canonical_stack()
    bedrock = DeterministicOverflowAdapter(provider_name="bedrock", should_fail=True)
    openrouter = DeterministicOverflowAdapter(provider_name="openrouter", should_fail=False)
    cp_app = create_control_plane_app(
        stack,
        worker_token="cascade-secret",
        overflow_adapters={"bedrock": bedrock, "openrouter": openrouter},
        initial_spot_state=SpotState.OVERFLOW_ACTIVE,
    )
    transport = httpx.ASGITransport(app=cp_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://cp") as client:
        # 1. Bedrock fails -> cascades seamlessly to OpenRouter (HTTP 200)
        r1 = await client.post(
            "/v1/chat/completions",
            json={"model": "pool_a", "messages": [{"role": "user", "content": "Cascade test"}]},
        )
        assert r1.status_code == 200
        assert r1.headers["x-nki-backend"] == "overflow-openrouter"
        assert len(bedrock.calls) == 1
        assert len(openrouter.calls) == 1

        # 2. Both fail -> HTTP 503
        openrouter.should_fail = True
        r2 = await client.post(
            "/v1/chat/completions",
            json={"model": "pool_a", "messages": [{"role": "user", "content": "Both fail"}]},
        )
        assert r2.status_code == 503

        # 3. Budget cap hit -> HTTP 429
        openrouter.should_fail = False
        cp_app.state.control_plane.budget_guard.cap_usd_per_min = 0.01
        r3 = await client.post(
            "/v1/chat/completions",
            json={"model": "pool_a", "messages": [{"role": "user", "content": "Over budget"}]},
        )
        assert r3.status_code == 429


@pytest.mark.asyncio
async def test_spot_watcher_imds_mock_heartbeat_and_neuron_telemetry_rule0() -> None:
    secret = "agent-worker-hmac-secret"
    stack = _canonical_stack()
    cp_app = create_control_plane_app(
        stack,
        worker_token=secret,
        initial_spot_state=SpotState.WARM_SPOT,
        instance_id="i-trn2-agent-01",
    )

    def _imds_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and request.url.path == "/latest/api/token":
            return httpx.Response(200, text="mock-imdsv2-token")
        assert request.headers.get("X-aws-ec2-metadata-token") == "mock-imdsv2-token"
        if request.url.path == "/latest/meta-data/spot/instance-action":
            return httpx.Response(
                200,
                json={"action": "terminate", "time": "2026-12-28T12:15:00Z"},
            )
        if request.url.path == "/latest/meta-data/events/recommendations/rebalance":
            return httpx.Response(200, json={"noticeTime": "2026-12-28T12:10:00Z"})
        return httpx.Response(404)

    imds_client = httpx.AsyncClient(transport=httpx.MockTransport(_imds_handler))
    cp_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=cp_app))

    try:
        watcher = SpotWatcher(
            instance_id="i-trn2-agent-01",
            control_plane_url="http://cp",
            worker_token=secret,
            imds_base_url="http://169.254.169.254",
            imds_client=imds_client,
            control_plane_client=cp_client,
        )
        signals = await watcher.poll_once()
        assert {s.signal_type for s in signals} == {
            "spot_termination",
            "rebalance_recommendation",
        }
        # Push termination signal -> Control Plane verifies HMAC and transitions FSM!
        term_sig = next(s for s in signals if s.signal_type == "spot_termination")
        push_resp = await watcher.push_signal(term_sig, timestamp_unix=int(time.time()))
        assert push_resp.status_code == 200
        # Because primary in_flight is 0, FSM immediately advances DRAINING -> OVERFLOW_ACTIVE
        assert cp_app.state.control_plane.fsm.state == SpotState.OVERFLOW_ACTIVE

        # Replacement sends READY heartbeat -> clean switchback to WARM_SPOT!
        hb_sender = HeartbeatSender(
            instance_id="i-trn2-agent-02",
            control_plane_url="http://cp",
            worker_token=secret,
            http_client=cp_client,
        )
        hb_resp = await hb_sender.send_once(
            build_heartbeat(
                instance_id="i-trn2-agent-02",
                spot_state=SpotState.WARM_SPOT,
                in_flight_requests=0,
                ready=True,
            ),
            timestamp_unix=int(time.time()) + 1,
        )
        assert hb_resp.status_code == 200
        assert cp_app.state.control_plane.fsm.state == SpotState.WARM_SPOT
    finally:
        await imds_client.aclose()
        await cp_client.aclose()

    # NeuronTelemetryCollector Rule-0 check on CPU sim + real monitor JSON parsing
    profile = load_hardware_profile("trn2.48xlarge")
    plan = _fallback_build_plan_from_stack(stack, profile)
    collector = NeuronTelemetryCollector(dev_dir=Path("/nonexistent-dev-dir"))
    sim_chips = collector.collect(plan, mode="sim")
    assert len(sim_chips) == 16
    assert all(c.temp_celsius is None and c.hbm_used_gib is None for c in sim_chips)

    parsed = collector.parse_neuron_monitor_snapshot(
        {
            "neuroncore_counters": {"neuroncores_in_use": {"0": {"neuroncore_utilization": 84.5}}},
            "memory_used": {"neuron_runtime_used_bytes_per_device": {"0": 48 * (1024**3)}},
            "neuron_hardware_info": {"device_temperatures_celsius": {"0": 62.5}},
            "neuron_hw_counters": {"neuronlink_errors_per_device": {"0": 0}},
        },
        plan,
    )
    assert parsed[0].lnc_utilization_pct == [84.5, None, None, None]
    assert parsed[0].hbm_used_gib == pytest.approx(48.0)
    assert parsed[0].temp_celsius == pytest.approx(62.5)
    assert parsed[0].neuronlink_errors == 0
    assert parsed[1].temp_celsius is None  # Unreported chips stay None!


def test_overflow_cascade_state_snapshot() -> None:
    cascade = OverflowCascade(["bedrock", "openrouter"], failure_threshold=1)
    assert cascade.available_providers() == ["bedrock", "openrouter"]
    cascade.record_failure("bedrock")
    assert cascade.available_providers() == ["openrouter"]
    assert cascade.states_snapshot() == {"bedrock": "OPEN", "openrouter": "CLOSED"}
    # Verify JSON serializable snapshot
    assert json.loads(json.dumps(cascade.states_snapshot()))["bedrock"] == "OPEN"
