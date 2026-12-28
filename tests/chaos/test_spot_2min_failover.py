# SPDX-License-Identifier: Apache-2.0
"""Gate 3 Local Chaos Simulation: 24 Concurrent Streams + IMDSv2 2-Min Spot Interruption & Switchback."""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CP_SRC = str(REPO_ROOT / "control_plane" / "src")
if CP_SRC not in sys.path:
    sys.path.insert(0, CP_SRC)

from core.overflow_adapters import DeterministicOverflowAdapter  # noqa: E402
from core.pii_firewall import PIIFirewall  # noqa: E402
from core.router import HTTPPrimaryBackendClient, create_control_plane_app  # noqa: E402
from core.state_machine import compute_webhook_signature  # noqa: E402
from nki_box.agent.spot_watcher import SpotWatcher  # noqa: E402
from nki_box.contracts.ir import StackConfig  # noqa: E402
from nki_box.contracts.telemetry import SpotState  # noqa: E402
from nki_box.gateway.app import DeterministicSimRunner, create_gateway_app  # noqa: E402

STACKS_DIR = REPO_ROOT / "configs" / "stacks"


def _load_canonical_stack() -> StackConfig:
    raw = yaml.safe_load((STACKS_DIR / "canonical_10_4_2.yaml").read_text(encoding="utf-8"))
    return StackConfig.model_validate(raw)


def _extract_openai_sse_text_and_done(raw_sse: str) -> tuple[str, bool]:
    parts: list[str] = []
    saw_done = False
    for line in raw_sse.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        if not payload:
            continue
        obj = json.loads(payload)
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if isinstance(delta.get("content"), str):
                parts.append(delta["content"])
    return "".join(parts), saw_done


def _extract_anthropic_sse_text_and_stop(raw_sse: str) -> tuple[str, bool, bool]:
    parts: list[str] = []
    saw_start = False
    saw_stop = False
    cur_event: str | None = None
    for line in raw_sse.splitlines():
        if line.startswith("event:"):
            cur_event = line[len("event:") :].strip()
            if cur_event == "message_start":
                saw_start = True
            elif cur_event == "message_stop":
                saw_stop = True
        elif line.startswith("data:") and cur_event == "content_block_delta":
            obj = json.loads(line[len("data:") :].strip())
            delta = obj.get("delta") or {}
            if delta.get("type") == "text_delta":
                parts.append(str(delta.get("text", "")))
    return "".join(parts), saw_start, saw_stop


@pytest.mark.gate3_chaos
@pytest.mark.asyncio
async def test_gate3_24_concurrent_streams_spot_2min_failover_zero_pii_leak_and_switchback() -> None:
    """End-to-end Gate 3 chaos test proving:
    - 0% HTTP 5xx across 24+ concurrent streaming OpenAI & Anthropic requests
    - 0 broken in-flight SSE streams (pinned to trn2 during 90s drain, zero mid-stream splicing)
    - Pre-first-token transparent retry when primary returns 503 during drain race
    - 0 raw PII leaks (VN CCCD, VN phone, email, Luhn card, AWS key, HF token) to Overflow
    - Clean switchback to WARM_SPOT when replacement node signals READY
    """
    stack = _load_canonical_stack()
    worker_secret = "chaos-gate3-hmac-secret"

    # 1. Primary trn2 Gateway served over real loopback TCP so HTTP/1.1 SSE streams live chunk-by-chunk!
    primary_runner = DeterministicSimRunner(
        thinking_secret=worker_secret,
        token_delay_sec=0.025,
    )
    primary_app = create_gateway_app(
        stack,
        mode="sim",
        backend_runner=primary_runner,
        thinking_secret=worker_secret,
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    uv_config = uvicorn.Config(primary_app, host="127.0.0.1", port=port, log_level="error")
    uv_server = uvicorn.Server(uv_config)
    server_task = asyncio.create_task(uv_server.serve())
    while not uv_server.started:
        await asyncio.sleep(0.01)

    primary_http = httpx.AsyncClient(timeout=30.0)
    primary_client = HTTPPrimaryBackendClient(
        base_url=f"http://127.0.0.1:{port}",
        http_client=primary_http,
    )

    # 2. Layer 3A External Control Plane with auditing Overflow adapters (Bedrock + OpenRouter)
    bedrock_adapter = DeterministicOverflowAdapter(
        provider_name="bedrock",
        token_delay_sec=0.002,
        echo_prompt=True,
    )
    openrouter_adapter = DeterministicOverflowAdapter(
        provider_name="openrouter",
        token_delay_sec=0.002,
        echo_prompt=True,
    )
    cp_app = create_control_plane_app(
        stack,
        worker_token=worker_secret,
        primary_client=primary_client,
        overflow_adapters={
            "bedrock": bedrock_adapter,
            "openrouter": openrouter_adapter,
        },
        initial_spot_state=SpotState.WARM_SPOT,
        instance_id="i-trn2-spot-01",
    )
    cp_http = httpx.AsyncClient(transport=httpx.ASGITransport(app=cp_app), base_url="http://cp")

    # 3. Synthetic PII samples injected into prompts to prove ZERO leaks to Overflow
    sample_cccd = "001095012345"
    sample_phone = "+84 912 345 678"
    sample_email = "chaos.customer@enterprise.vn"
    sample_card = "4532-0151-1283-0366"
    sample_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    sample_hf = "hf_" + "ChaosTokenForGateThree99"
    pii_values = [sample_cccd, sample_phone, sample_email, sample_card, sample_aws, sample_hf]

    # Mock IMDSv2 server returning 2-minute Spot termination notice
    imds_terminate = {"active": False}

    def _mock_imds(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and request.url.path == "/latest/api/token":
            return httpx.Response(200, text="chaos-imds-token")
        if request.url.path == "/latest/meta-data/spot/instance-action" and imds_terminate["active"]:
            return httpx.Response(200, json={"action": "terminate", "time": "2026-12-28T12:20:00Z"})
        return httpx.Response(404)

    imds_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_imds))
    watcher = SpotWatcher(
        instance_id="i-trn2-spot-01",
        control_plane_url="http://cp",
        worker_token=worker_secret,
        imds_base_url="http://169.254.169.254",
        imds_client=imds_http,
        control_plane_client=cp_http,
    )

    async def _run_stream_request(idx: int, *, use_anthropic: bool, include_pii: bool) -> dict[str, Any]:
        prompt = (
            f"Stream #{idx} verify CCCD {sample_cccd}, phone {sample_phone}, "
            f"email {sample_email}, card {sample_card}, aws {sample_aws}, hf {sample_hf}."
            if include_pii
            else f"Stream #{idx} summarize 4x4 torus routing for Trainium2 pipeline stages."
        )
        if use_anthropic:
            resp = await cp_http.post(
                "/v1/messages",
                json={
                    "model": "pool_a",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                    "stream": True,
                },
            )
            text, saw_start, saw_stop = _extract_anthropic_sse_text_and_stop(resp.text)
            stream_complete = saw_start and saw_stop
        else:
            resp = await cp_http.post(
                "/v1/chat/completions",
                json={
                    "model": "pool_a",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            text, stream_complete = _extract_openai_sse_text_and_done(resp.text)

        return {
            "idx": idx,
            "protocol": "anthropic" if use_anthropic else "openai",
            "status_code": resp.status_code,
            "backend": resp.headers.get("x-nki-backend", ""),
            "spot_state": resp.headers.get("x-nki-spot-state", ""),
            "failover_reason": resp.headers.get("x-nki-failover-reason", ""),
            "stream_complete": stream_complete,
            "text": text,
            "include_pii": include_pii,
        }

    try:
        # --- PHASE A: Launch 12 concurrent streaming requests on WARM_SPOT (primary trn2) ---
        wave1_tasks = [
            asyncio.create_task(
                _run_stream_request(i, use_anthropic=(i % 2 == 1), include_pii=(i % 3 == 0))
            )
            for i in range(12)
        ]

        # Wait deterministically until Wave 1 streams are actively in-flight on primary trn2
        deadline = time.monotonic() + 3.0
        while cp_app.state.control_plane.telemetry.in_flight_primary < 6 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert cp_app.state.control_plane.telemetry.in_flight_primary >= 6

        # --- PHASE B: Inject IMDSv2 2-min Spot termination mid-flight! ---
        imds_terminate["active"] = True
        signals = await watcher.poll_once()
        assert len(signals) == 1 and signals[0].signal_type == "spot_termination"

        sig_resp = await watcher.push_signal(signals[0], timestamp_unix=int(time.time()))
        assert sig_resp.status_code == 200
        # Because Wave 1 streams are still in-flight, FSM MUST enter DRAINING_2MIN!
        assert cp_app.state.control_plane.fsm.state == SpotState.DRAINING_2MIN

        # Primary Gateway also begins local draining (rejects new direct admissions with 503)
        primary_app.state.gateway.begin_drain(90)

        # --- PHASE C: Launch 12 MORE concurrent streaming requests (total = 24!) during DRAIN/OVERFLOW ---
        wave2_tasks = [
            asyncio.create_task(
                _run_stream_request(12 + i, use_anthropic=(i % 2 == 0), include_pii=True)
            )
            for i in range(12)
        ]

        wave1_results, wave2_results = await asyncio.gather(
            asyncio.gather(*wave1_tasks),
            asyncio.gather(*wave2_tasks),
        )

        # Every single one of the 24 concurrent streams MUST succeed (0% 5xx, 0 broken SSE)!
        all_24 = list(wave1_results) + list(wave2_results)
        assert len(all_24) == 24
        for res in all_24:
            assert res["status_code"] == 200, f"Non-200 response in chaos run: {res}"
            assert res["stream_complete"] is True, f"Broken SSE stream in chaos run: {res}"
            assert len(res["text"]) > 0

        # Wave 1 streams remained pinned to primary trn2 (zero mid-stream model splicing!)
        assert all(r["backend"].startswith("trn2") for r in wave1_results)
        # Wave 2 streams routed cleanly to Overflow (Bedrock) while draining/overflowing!
        assert all(r["backend"] == "overflow-bedrock" for r in wave2_results)

        # Once all Wave 1 in-flight streams drained, FSM MUST have transitioned to OVERFLOW_ACTIVE!
        assert cp_app.state.control_plane.telemetry.in_flight_primary == 0
        assert cp_app.state.control_plane.fsm.state == SpotState.OVERFLOW_ACTIVE

        # --- PHASE D: Verify ZERO raw PII leaks to Overflow + Lossless client unmasking! ---
        audit_firewall = PIIFirewall(fail_closed=True)
        assert len(bedrock_adapter.calls) == 12
        for call in bedrock_adapter.calls:
            assert audit_firewall.contains_raw_pii(call.received_text) == [], (
                f"Raw PII leaked to Overflow: {call.received_text}"
            )
            for raw_pii in pii_values:
                assert raw_pii not in call.received_text, f"Raw value {raw_pii} leaked to Overflow!"

        # Clients received properly unmasked PII back from Overflow streams!
        for res in wave2_results:
            assert sample_cccd in res["text"]
            assert sample_phone in res["text"]
            assert sample_email in res["text"]
            assert "[PII_" not in res["text"]

        # --- PHASE E: Verify Pre-First-Token Transparent Retry (primary returns 503 before token 1) ---
        # Temporarily force FSM back to WARM_SPOT while primary_app is STILL draining (503)
        cp_app.state.control_plane.fsm._state = SpotState.WARM_SPOT  # noqa: SLF001
        retry_res = await _run_stream_request(99, use_anthropic=False, include_pii=True)
        assert retry_res["status_code"] == 200
        assert retry_res["stream_complete"] is True
        assert retry_res["backend"] == "overflow-bedrock"
        assert retry_res["failover_reason"] == "pre_first_token_retry"
        assert audit_firewall.contains_raw_pii(bedrock_adapter.calls[-1].received_text) == []

        # --- PHASE F: Step 3 Switchback (BOOTING_REPLACEMENT -> HYDRATING_NEFF -> READY -> WARM_SPOT) ---
        cp_app.state.control_plane.fsm._state = SpotState.OVERFLOW_ACTIVE  # noqa: SLF001
        base_ts = int(time.time()) + 10

        async def _post_lifecycle(stage: str, offset: int, extra: dict[str, Any] | None = None) -> None:
            payload: dict[str, Any] = {"stage": stage, "instance_id": "i-trn2-spot-02"}
            if extra:
                payload.update(extra)
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            ts = base_ts + offset
            sig = compute_webhook_signature(body, ts, worker_secret)
            resp = await cp_http.post(
                "/internal/spot/lifecycle",
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-NKI-Timestamp": str(ts),
                    "X-NKI-Signature": sig,
                },
            )
            assert resp.status_code == 200

        await _post_lifecycle("BOOTING_REPLACEMENT", 1)
        assert cp_app.state.control_plane.fsm.state == SpotState.BOOTING_REPLACEMENT

        await _post_lifecycle(
            "HYDRATING_NEFF",
            2,
            {"neff_pct": 65.0, "weights_pct": 50.0, "hydrated_gib": 310.0, "total_gib": 633.2},
        )
        assert cp_app.state.control_plane.fsm.state == SpotState.HYDRATING_NEFF

        # Replacement node is ready to admit traffic again!
        primary_app.state.gateway.end_drain()
        await _post_lifecycle("READY", 3)
        assert cp_app.state.control_plane.fsm.state == SpotState.WARM_SPOT
        assert cp_app.state.control_plane.fsm.instance_id == "i-trn2-spot-02"

        # Post-switchback traffic routes cleanly back to primary trn2!
        post_res = await _run_stream_request(100, use_anthropic=True, include_pii=False)
        assert post_res["status_code"] == 200
        assert post_res["stream_complete"] is True
        assert post_res["backend"].startswith("trn2")
        assert post_res["spot_state"] == SpotState.WARM_SPOT.value
    finally:
        await imds_http.aclose()
        await cp_http.aclose()
        await primary_http.aclose()
        uv_server.should_exit = True
        await server_task
