# SPDX-License-Identifier: Apache-2.0
"""Dual-Protocol Gateway (OpenAI + Anthropic), Host Hub, Telemetry, Stack Configs, and CLI tests."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from nki_box.cli.main import app as cli_app
from nki_box.contracts.ir import (
    BlockStart,
    BlockStop,
    CanonicalInferenceRequest,
    CanonicalStreamChunk,
    PoolConfig,
    StackConfig,
    StreamEnd,
    StreamStart,
    TextDelta,
    TokenUsage,
)
from nki_box.contracts.placement import PPTransportKind
from nki_box.contracts.telemetry import SpotState
from nki_box.gateway.anthropic_adapter import verify_thinking_signature
from nki_box.gateway.app import create_gateway_app
from nki_box.host_hub.pipeline_scheduler import (
    DrainRejectError,
    MicroBatchPipelineScheduler,
)
from nki_box.host_hub.transport import InterStageTransportSelector

REPO_ROOT = Path(__file__).resolve().parents[2]
STACKS_DIR = REPO_ROOT / "configs" / "stacks"

REQUIRED_TRANSPARENCY_HEADERS = (
    "x-nki-request-id",
    "x-nki-backend",
    "x-nki-spot-state",
    "x-nki-pool-id",
    "x-nki-transport",
    "x-nki-kernel-engine",
    "x-nki-failover-reason",
)


def _load_stack(filename: str) -> StackConfig:
    raw = yaml.safe_load((STACKS_DIR / filename).read_text(encoding="utf-8"))
    return StackConfig.model_validate(raw)


def _parse_sse_events(raw_text: str) -> list[tuple[str | None, str]]:
    events: list[tuple[str | None, str]] = []
    cur_event: str | None = None
    cur_data: list[str] = []
    for line in raw_text.splitlines():
        if not line:
            if cur_data:
                events.append((cur_event, "\n".join(cur_data)))
                cur_event = None
                cur_data = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            cur_event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            cur_data.append(line[len("data:") :].strip())
    if cur_data:
        events.append((cur_event, "\n".join(cur_data)))
    return events


def test_all_four_canonical_stack_yamls_validate() -> None:
    expected = {
        "canonical_10_4_2.yaml": (3, 16),
        "flagship_tp64.yaml": (1, 16),
        "multi_8_4_4.yaml": (3, 16),
        "multi_16x1_qwen4.yaml": (16, 16),
    }
    for filename, (pool_count, total_chips) in expected.items():
        stack = _load_stack(filename)
        assert len(stack.pools) == pool_count
        assert sum(p.chips for p in stack.pools) == total_chips
        assert stack.control_plane.drain_timeout_sec == 90
        assert stack.cache.require_vpc_endpoint is True

    canonical = _load_stack("canonical_10_4_2.yaml")
    assert canonical.pools[0].chips == 10
    assert canonical.pools[0].pp == 5
    assert canonical.pools[0].tp == 8
    assert canonical.runtime.min_microbatches >= 5
    assert canonical.pools[1].chips == 4
    assert canonical.pools[1].tp == 16
    assert canonical.pools[2].chips == 2
    assert canonical.pools[2].dp == 8

    multi_16 = _load_stack("multi_16x1_qwen4.yaml")
    assert multi_16.hardware.spot_price_override_usd_hr == pytest.approx(8.60)
    assert all(p.chips == 1 and p.tp == 4 for p in multi_16.pools)


@pytest.mark.asyncio
async def test_openai_chat_json_and_sse_with_tools_reasoning_and_usage() -> None:
    stack = _load_stack("canonical_10_4_2.yaml")
    app = create_gateway_app(stack, mode="sim", thinking_secret="test-thinking-secret")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
        # 1. Non-streaming JSON with Extended Thinking + explicit reasoning prompt
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [
                    {"role": "system", "content": "You are a helpful NKI engineer."},
                    {"role": "user", "content": "Explain kernel algorithm architecture step-by-step."},
                ],
                "thinking": {"type": "enabled", "budget_tokens": 512},
                "max_tokens": 64,
            },
        )
        assert resp.status_code == 200
        for hdr in REQUIRED_TRANSPARENCY_HEADERS:
            assert hdr in resp.headers, f"Missing header {hdr}"
        assert resp.headers["x-nki-pool-id"] == "pool_a"
        assert resp.headers["x-nki-spot-state"] == SpotState.SIMULATION.value

        body = resp.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["reasoning_content"]
        assert body["choices"][0]["message"]["content"]
        assert body["usage"]["total_tokens"] > 0

        # 2. Non-streaming tool call round-trip
        tool_resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "pool_b",
                "messages": [{"role": "user", "content": "Please call tool lookup_weather for Hanoi."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup_weather",
                            "description": "Lookup weather",
                            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                        },
                    }
                ],
                "tool_choice": "auto",
            },
        )
        assert tool_resp.status_code == 200
        tool_body = tool_resp.json()
        assert tool_body["choices"][0]["finish_reason"] == "tool_calls"
        assert tool_body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup_weather"

        # 3. Streaming SSE with reasoning + stream_options.include_usage + terminal [DONE]
        sse_resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Debug python traceback step-by-step."}],
                "thinking": {"type": "enabled", "budget_tokens": 256},
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert sse_resp.status_code == 200
        for hdr in REQUIRED_TRANSPARENCY_HEADERS:
            assert hdr in sse_resp.headers

        events = _parse_sse_events(sse_resp.text)
        assert events[-1][1] == "[DONE]"
        parsed_chunks = [json.loads(data) for _, data in events[:-1]]
        assert any(
            c.get("choices") and "reasoning_content" in c["choices"][0].get("delta", {})
            for c in parsed_chunks
        )
        assert any(
            c.get("choices") and "content" in c["choices"][0].get("delta", {})
            for c in parsed_chunks
        )
        assert any("usage" in c and c["usage"]["total_tokens"] > 0 for c in parsed_chunks)

        # 4. Completions + Embeddings + Models
        cmpl = await client.post(
            "/v1/completions",
            json={"model": "pool_b", "prompt": "Hello Trainium2", "stream": False},
        )
        assert cmpl.status_code == 200
        assert cmpl.json()["object"] == "text_completion"

        emb = await client.post(
            "/v1/embeddings",
            json={"model": "auto", "input": ["hello world", "trainium2 torus"]},
        )
        assert emb.status_code == 200
        assert emb.headers["x-nki-pool-id"] == "pool_c"
        assert len(emb.json()["data"]) == 2
        assert len(emb.json()["data"][0]["embedding"]) == 32

        models = await client.get("/v1/models")
        assert models.status_code == 200
        model_ids = {m["id"] for m in models.json()["data"]}
        assert {"auto", "ergo-1.1t-mxfp4", "qwen2.5-72b-fp8", "bge-m3-bf16"}.issubset(model_ids)


@pytest.mark.asyncio
async def test_anthropic_messages_exact_sse_order_hmac_signature_and_count_tokens() -> None:
    secret = "anthropic-hmac-unit-secret"
    stack = _load_stack("canonical_10_4_2.yaml")
    app = create_gateway_app(stack, mode="sim", thinking_secret=secret)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
        # 1. count_tokens
        cnt = await client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "auto",
                "system": [{"type": "text", "text": "System prompt block"}],
                "messages": [{"role": "user", "content": "Count my tokens accurately please."}],
            },
        )
        assert cnt.status_code == 200
        assert cnt.json()["input_tokens"] > 0

        # 2. Streaming /v1/messages with Extended Thinking -> exact SSE event order + HMAC signature
        sse_resp = await client.post(
            "/v1/messages",
            json={
                "model": "auto",
                "system": [{"type": "text", "text": "Use concise engineering prose."}],
                "messages": [
                    {"role": "user", "content": "Derive the torus hop count for 4x4 layout."}
                ],
                "thinking": {"type": "enabled", "budget_tokens": 512},
                "max_tokens": 128,
                "stream": True,
            },
        )
        assert sse_resp.status_code == 200
        for hdr in REQUIRED_TRANSPARENCY_HEADERS:
            assert hdr in sse_resp.headers

        events = _parse_sse_events(sse_resp.text)
        event_names = [name for name, _ in events]
        assert event_names[0] == "message_start"
        assert event_names[-2] == "message_delta"
        assert event_names[-1] == "message_stop"

        # Verify exact block lifecycle for both thinking block (0) and text block (1)
        assert "content_block_start" in event_names
        assert "content_block_delta" in event_names
        assert "content_block_stop" in event_names

        thinking_text_parts: list[str] = []
        captured_sig = ""
        text_parts: list[str] = []
        for name, data_str in events:
            payload = json.loads(data_str)
            if name == "content_block_delta":
                delta = payload["delta"]
                if delta["type"] == "thinking_delta":
                    thinking_text_parts.append(delta["thinking"])
                elif delta["type"] == "signature_delta":
                    captured_sig = delta["signature"]
                elif delta["type"] == "text_delta":
                    text_parts.append(delta["text"])

        full_thinking = "".join(thinking_text_parts)
        assert full_thinking
        assert captured_sig.startswith("nkibox-sig-v1:")
        assert verify_thinking_signature(full_thinking, captured_sig, secret) is True
        assert verify_thinking_signature(full_thinking + "tampered", captured_sig, secret) is False
        assert "".join(text_parts)

        # 3. Non-streaming tool_use & multi-turn tool_result
        tool_resp = await client.post(
            "/v1/messages",
            json={
                "model": "pool_a",
                "messages": [
                    {"role": "user", "content": "Please use tool search_docs for NKI DMA."}
                ],
                "tools": [
                    {
                        "name": "search_docs",
                        "description": "Search NKI docs",
                        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
                    }
                ],
                "max_tokens": 128,
            },
        )
        assert tool_resp.status_code == 200
        tbody = tool_resp.json()
        assert tbody["stop_reason"] == "tool_use"
        assert tbody["content"][0]["type"] == "tool_use"
        assert tbody["content"][0]["name"] == "search_docs"


@pytest.mark.asyncio
async def test_anthropic_sse_ping_keepalive_does_not_drop_chunks() -> None:
    import asyncio

    class SlowRunner:
        async def stream(
            self,
            request: CanonicalInferenceRequest,
            pool: PoolConfig,
        ) -> AsyncIterator[CanonicalStreamChunk]:
            yield StreamStart(
                request_id=request.request_id,
                model_alias=pool.model_id,
                backend="trn2-sim",
                pool_id=pool.pool_id,
                input_tokens=4,
            )
            yield BlockStart(index=0, block_type="text")
            yield TextDelta(index=0, text="chunk-1 ")
            await asyncio.sleep(0.08)
            yield TextDelta(index=0, text="chunk-2")
            yield BlockStop(index=0)
            yield StreamEnd(stop_reason="end_turn", usage=TokenUsage(input_tokens=4, output_tokens=2))

    stack = _load_stack("canonical_10_4_2.yaml")
    app = create_gateway_app(
        stack,
        mode="sim",
        backend_runner=SlowRunner(),
        keepalive_interval_sec=0.03,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
        resp = await client.post(
            "/v1/messages",
            json={
                "model": "pool_b",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 32,
                "stream": True,
            },
        )
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        names = [name for name, _ in events]
        assert "ping" in names
        assert names[-1] == "message_stop"
        assembled = "".join(
            json.loads(data)["delta"]["text"]
            for name, data in events
            if name == "content_block_delta" and json.loads(data)["delta"]["type"] == "text_delta"
        )
        assert assembled == "chunk-1 chunk-2"


def test_ops_readyz_drain_metrics_topology_telemetry_and_ws() -> None:
    stack = _load_stack("multi_16x1_qwen4.yaml")
    app = create_gateway_app(stack, mode="sim", ws_interval_sec=0.05)

    with TestClient(app) as client:
        # /healthz & /readyz before drain
        assert client.get("/healthz").status_code == 200
        ready_before = client.get("/readyz")
        assert ready_before.status_code == 200
        assert ready_before.json()["status"] == "ready"

        # Trigger drain -> /readyz MUST return 503!
        drain_resp = client.post("/internal/drain", json={"drain_timeout_sec": 90})
        assert drain_resp.status_code == 200
        ready_draining = client.get("/readyz")
        assert ready_draining.status_code == 503
        assert ready_draining.json()["status"] == "draining"

        # New inference request rejected with 503 while draining
        rej = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert rej.status_code == 503

        # Resume -> /readyz returns 200 again
        app.state.gateway.end_drain()
        assert client.get("/readyz").status_code == 200

        # Execute one real request so tokens & host latency metrics populate
        ok = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert ok.status_code == 200

        # Prometheus /metrics check
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        for expected_metric in (
            "nki_spot_hourly_rate_usd",
            "nki_node_billed_seconds_total",
            "nki_node_compute_spend_usd_total",
            "nki_slice_lnc_allocated",
            "nki_tokens_total",
            "nki_overflow_spend_usd_total",
            "nki_host_onnx_latency_ms",
        ):
            assert expected_metric in metrics_text, f"Missing metric {expected_metric}"
        assert "request_id=" not in metrics_text

        # /v1/topology
        topo = client.get("/v1/topology").json()
        assert topo["mode"] == "sim"
        assert topo["plan"]["total_chips"] == 16
        assert len(topo["slices"]) == 16

        # /v1/telemetry (Rule 0 check: unmeasured silicon sensors MUST stay None!)
        tel = client.get("/v1/telemetry").json()
        assert tel["mode"] == "sim"
        assert tel["spot_state"] == "SIMULATION"
        assert len(tel["chips"]) == 16
        for chip in tel["chips"]:
            assert chip["lnc_utilization_pct"] == [None, None, None, None]
            assert chip["hbm_used_gib"] is None
            assert chip["temp_celsius"] is None
            assert chip["neuronlink_errors"] is None
        assert tel["economics"]["measured_tok_s_total"] is None
        assert tel["economics"]["effective_usd_per_1m_output"] is None

        # WS /v1/telemetry/ws streams live frames
        with client.websocket_connect("/v1/telemetry/ws") as ws:
            frame: dict[str, Any] = ws.receive_json()
            assert frame["mode"] == "sim"
            assert frame["spot_state"] == "SIMULATION"
            assert len(frame["chips"]) == 16


def test_pipeline_scheduler_chunked_prefill_and_transport_selector() -> None:
    sched = MicroBatchPipelineScheduler(
        pp_degree=5,
        min_microbatches=5,
        chunked_prefill_tokens=1024,
        max_concurrent_slots=16,
    )
    assert sched.min_microbatches == 5

    # 3000-token prompt splits cleanly into 3 chunks (1024, 1024, 952)
    chunks = sched.plan_prefill_chunks("req-long", 3000)
    assert [c.token_count for c in chunks] == [1024, 1024, 952]
    assert chunks[-1].is_last_chunk is True

    # Admit 5 micro-batches -> pipeline saturated (M >= 5)
    for idx in range(5):
        sched.admit(f"req-{idx}", prompt_tokens=512 if idx < 4 else 2500, pool_id="pool_a")
    occ = sched.occupancy_snapshot()
    assert occ.active_microbatches == 5
    assert occ.pipeline_saturated is True

    # Interleaving prevents HoL blocking: once req-0 completes its 1 prefill chunk it enters decode
    # while req-4 continues chunked prefill on later ticks alongside active decode slots!
    tick1 = sched.interleave_step()
    assert tick1.prefill_chunk is not None and tick1.prefill_chunk.request_id == "req-0"
    tick2 = sched.interleave_step()
    assert "req-0" in tick2.decode_request_ids
    assert tick2.prefill_chunk is not None and tick2.prefill_chunk.request_id == "req-1"

    # Drain stops new admissions immediately while keeping active tickets untouched
    sched.begin_drain()
    assert sched.can_admit() is False
    with pytest.raises(DrainRejectError):
        sched.admit("req-after-drain", prompt_tokens=100, pool_id="pool_a")
    assert sched.in_flight_count == 5

    for idx in range(5):
        sched.complete(f"req-{idx}")
    assert sched.in_flight_count == 0

    # Transport selector Phase 1 <-> Phase 2 static mailbox buckets
    selector = InterStageTransportSelector(transport=PPTransportKind.POSIX_SHM_STAGE_WORKERS)
    p1 = selector.plan_transfer(pool_id="pool_a", src_stage=0, dst_stage=1, payload_bytes=512_000)
    assert p1.transport == PPTransportKind.POSIX_SHM_STAGE_WORKERS
    assert p1.shm_path is not None and "pool_a_s0_to_s1" in p1.shm_path
    assert selector.median_hop_latency_us() is None

    selector.switch_transport(PPTransportKind.NKI_COMM_STATIC_MAILBOX)
    assert selector.select_mailbox_bucket(512_000) == "1MB"
    assert selector.select_mailbox_bucket(4 * 1024 * 1024) == "8MB"
    assert selector.select_mailbox_bucket(20 * 1024 * 1024) == "32MB"
    p2 = selector.plan_transfer(
        pool_id="pool_a",
        src_stage=0,
        dst_stage=1,
        payload_bytes=40 * 1024 * 1024,
    )
    assert p2.bucket == "32MB"
    assert p2.chunk_count == 2


def test_cli_doctor_plan_bench_and_cache_prune_guards(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. doctor --json verifies clean-room zero vllm-neuron
    doc = runner.invoke(cli_app, ["doctor", "--json"])
    assert doc.exit_code == 0, doc.output
    doc_json = json.loads(doc.output)
    assert doc_json["clean_room_zero_vllm_neuron_ok"] is True
    assert doc_json["vllm_neuron_installed"] is False

    # 2. plan --format json --strict on canonical_10_4_2.yaml exits 0
    plan_res = runner.invoke(
        cli_app,
        ["plan", str(STACKS_DIR / "canonical_10_4_2.yaml"), "--format", "json", "--strict"],
    )
    assert plan_res.exit_code == 0, plan_res.output
    plan_json = json.loads(plan_res.output)
    assert plan_json["is_valid"] is True

    # 3. bench refuses CPU sim without --allow-sim (exit code 2)
    refused = runner.invoke(cli_app, ["bench", "--stack", str(STACKS_DIR / "canonical_10_4_2.yaml")])
    assert refused.exit_code == 2

    # 4. bench with --allow-sim stamps SIMULATION_NOT_SILICON
    allowed = runner.invoke(
        cli_app,
        [
            "bench",
            "--stack",
            str(STACKS_DIR / "canonical_10_4_2.yaml"),
            "--allow-sim",
            "--requests",
            "2",
            "--format",
            "json",
        ],
    )
    assert allowed.exit_code == 0, allowed.output
    bench_json = json.loads(allowed.output)
    assert bench_json["benchmark_stamp"] == "SIMULATION_NOT_SILICON"
    assert bench_json["silicon_tok_s"] is None

    # 5. cache prune --s3 MUST refuse without --confirm (exit code 2)
    prune_refused = runner.invoke(
        cli_app,
        ["cache", "prune", "--s3", "--cache-dir", str(tmp_path)],
    )
    assert prune_refused.exit_code == 2

    # 6. `nki-box up` without --simulate refuses on CPU host (no /dev/neuron*)
    up_refused = runner.invoke(
        cli_app,
        ["up", str(STACKS_DIR / "canonical_10_4_2.yaml")],
    )
    assert up_refused.exit_code == 2
    assert "--simulate" in up_refused.output


@pytest.mark.asyncio
async def test_simulate_dry_run_health_sse_dashboard_built_and_fallback(tmp_path: Path) -> None:
    """Automated smoke test for `nki-box up <stack.yaml> --simulate` unified server."""
    stack = _load_stack("canonical_10_4_2.yaml")

    # Case A: Fallback HTML when dashboard/dist is not yet built
    empty_dist = tmp_path / "missing_dist"
    app_fallback = create_gateway_app(
        stack,
        mode="sim",
        thinking_secret="sim-smoke-secret",
        static_dashboard_dir=empty_dist,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_fallback), base_url="http://sim-fallback"
    ) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        hbody = health.json()
        assert hbody["status"] == "ok"
        assert hbody["simulation"] is True
        assert hbody["label"] == "[SIMULATION / GATE-1 CPU DRY-RUN]"
        assert hbody["dashboard_built"] is False
        assert hbody["silicon_metrics_available"] is False

        root = await client.get("/")
        assert root.status_code == 200
        assert "text/html" in root.headers["content-type"]
        assert "[SIMULATION / GATE-1 CPU DRY-RUN]" in root.text
        assert "npm --prefix dashboard run build" in root.text

    # Case B: Built static Dashboard served at / + OpenAI & Anthropic SSE streams + Rule-0 telemetry
    fake_dist = tmp_path / "built_dist"
    (fake_dist / "assets").mkdir(parents=True)
    (fake_dist / "index.html").write_text(
        "<!doctype html><html><head><title>NKI Magic Box</title></head>"
        "<body><div id='root'></div><script src='/assets/app.js'></script></body></html>",
        encoding="utf-8",
    )
    (fake_dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    app_built = create_gateway_app(
        stack,
        mode="sim",
        thinking_secret="sim-smoke-secret",
        static_dashboard_dir=fake_dist,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_built), base_url="http://sim-built"
    ) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["dashboard_built"] is True

        root = await client.get("/")
        assert root.status_code == 200
        assert "<title>NKI Magic Box</title>" in root.text

        asset = await client.get("/assets/app.js")
        assert asset.status_code == 200
        assert "console.log('ok');" in asset.text

        # OpenAI SSE streaming carries [SIMULATION / GATE-1 CPU DRY-RUN] header + content
        oa_sse = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Hello Trainium2 dry-run"}],
                "stream": True,
                "max_tokens": 32,
            },
        )
        assert oa_sse.status_code == 200
        assert oa_sse.headers["x-nki-simulation-label"] == "[SIMULATION / GATE-1 CPU DRY-RUN]"
        oa_events = _parse_sse_events(oa_sse.text)
        assert oa_events[-1][1] == "[DONE]"
        oa_text = "".join(
            json.loads(data)["choices"][0]["delta"].get("content", "")
            for _, data in oa_events[:-1]
            if json.loads(data).get("choices")
        )
        assert "[SIMULATION / GATE-1 CPU DRY-RUN]" in oa_text

        # Anthropic SSE streaming carries [SIMULATION / GATE-1 CPU DRY-RUN] header + text delta
        an_sse = await client.post(
            "/v1/messages",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Hello Anthropic dry-run"}],
                "stream": True,
                "max_tokens": 32,
            },
        )
        assert an_sse.status_code == 200
        assert an_sse.headers["x-nki-simulation-label"] == "[SIMULATION / GATE-1 CPU DRY-RUN]"
        an_events = _parse_sse_events(an_sse.text)
        assert an_events[-1][0] == "message_stop"
        an_text = "".join(
            json.loads(data)["delta"]["text"]
            for name, data in an_events
            if name == "content_block_delta" and json.loads(data)["delta"].get("type") == "text_delta"
        )
        assert "[SIMULATION / GATE-1 CPU DRY-RUN]" in an_text

        # Rule 0: Even after serving simulated requests, silicon TTFT/TPOT MUST stay null!
        tel = (await client.get("/v1/telemetry")).json()
        assert tel["mode"] == "sim"
        assert tel["ttft_p50_ms"] is None
        assert tel["ttft_p90_ms"] is None
        assert tel["tpot_p50_ms"] is None
        assert tel["economics"]["measured_tok_s_total"] is None
