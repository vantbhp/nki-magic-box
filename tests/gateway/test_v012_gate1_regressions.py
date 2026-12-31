# SPDX-License-Identifier: Apache-2.0
"""Comprehensive v0.1.2-gate1 regression tests for Mesh contract, Gateway security, Silicon safety & CLI."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import json
import re
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from nki_box import __version__
from nki_box.agent.neuron_telemetry import NeuronTelemetryCollector
from nki_box.cache.key_builder import NeffCacheDescriptor
from nki_box.cli.main import app as cli_app
from nki_box.cli.main import resolve_kernel_policy_override
from nki_box.contracts.archetype import QuantFormat
from nki_box.contracts.hardware import load_hardware_profile
from nki_box.contracts.ir import (
    BlockStart,
    BlockStop,
    CanonicalInferenceRequest,
    CanonicalStreamChunk,
    HardwareStackSection,
    PoolConfig,
    StackConfig,
    StackMetadata,
    StreamEnd,
    StreamStart,
    TextDelta,
    TokenUsage,
)
from nki_box.contracts.kernel import KernelPolicy
from nki_box.contracts.placement import PoolRole, PresetKind
from nki_box.gateway.app import create_gateway_app
from nki_box.host_hub.pipeline_scheduler import MicroBatchPipelineScheduler
from nki_box.kernels.attn import flash_attn_gqa_split_kv as attn_mod
from nki_box.kernels.attn import validate_flash_attn_gqa_shapes
from nki_box.kernels.mxfp4 import validate_trn2_mxfp4_gemm_shapes
from nki_box.kernels.norm_quant import (
    TRN2_FP8_E4M3_MAX,
    reference_fused_rmsnorm_quant,
    validate_rmsnorm_quant_shapes,
)
from nki_box.kernels.norm_quant import fused_rmsnorm_quant as norm_mod
from nki_box.planner.mesh_export import build_mesh_export_document
from nki_box.planner.solver import solve_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
STACKS_DIR = REPO_ROOT / "configs" / "stacks"
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def _load_stack(filename: str) -> StackConfig:
    raw = yaml.safe_load((STACKS_DIR / filename).read_text(encoding="utf-8"))
    return StackConfig.model_validate(raw)


def _extract_prom_value(metrics_text: str, metric_name: str, *, pool_id: str) -> float:
    pattern = re.compile(
        rf"^{re.escape(metric_name)}\{{([^}}]*)\}}\s+([0-9eE.+-]+)$",
        re.MULTILINE,
    )
    for match in pattern.finditer(metrics_text):
        labels_raw, value_raw = match.group(1), match.group(2)
        if f'pool_id="{pool_id}"' in labels_raw:
            return float(value_raw)
    raise AssertionError(f"Metric {metric_name} for pool_id={pool_id!r} not found in:\n{metrics_text}")


# --- 1. Four Required MagicBoxMesh Prometheus Metrics ---


@pytest.mark.asyncio
async def test_mesh_prometheus_four_required_gauges_idle_and_live_updates() -> None:
    """Verify all 4 nki_box_* gauges initialize at 0.0 on startup and update live during inference."""
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingRunner:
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
                input_tokens=128,
            )
            yield BlockStart(index=0, block_type="text")
            started.set()
            await release.wait()
            yield TextDelta(index=0, text="ok")
            yield BlockStop(index=0)
            yield StreamEnd(
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=128, output_tokens=1),
            )

    stack = _load_stack("canonical_10_4_2.yaml")
    app = create_gateway_app(stack, mode="sim", backend_runner=BlockingRunner())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://127.0.0.1:8000",
    ) as client:
        # Idle startup: all 4 gauges must exist at 0.0 for every configured pool/model
        idle_metrics = (await client.get("/metrics")).text
        for gauge_name in (
            "nki_box_inflight_requests",
            "nki_box_queue_depth",
            "nki_box_kv_cache_utilization",
            "nki_box_prefix_cache_hit_rate",
        ):
            for pool in stack.pools:
                assert f'{gauge_name}{{model_name="{pool.model_id}",pool_id="{pool.pool_id}",' in idle_metrics
                assert _extract_prom_value(idle_metrics, gauge_name, pool_id=pool.pool_id) == 0.0

        shared_prefix = "System prompt shared across requests for prefix caching verification. " * 6
        req_task = asyncio.create_task(
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "pool_a",
                    "messages": [{"role": "user", "content": shared_prefix + "Turn 1"}],
                    "max_tokens": 16,
                },
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)

        # Mid-flight scrape: inflight == 1.0 and kv_cache_utilization in (0.0, 1.0]
        live_metrics = (await client.get("/metrics")).text
        assert _extract_prom_value(live_metrics, "nki_box_inflight_requests", pool_id="pool_a") == 1.0
        kv_live = _extract_prom_value(live_metrics, "nki_box_kv_cache_utilization", pool_id="pool_a")
        assert 0.0 < kv_live <= 1.0

        release.set()
        resp1 = await req_task
        assert resp1.status_code == 200

        # Post-completion: inflight returns to 0.0
        after_first = (await client.get("/metrics")).text
        assert _extract_prom_value(after_first, "nki_box_inflight_requests", pool_id="pool_a") == 0.0
        assert _extract_prom_value(after_first, "nki_box_prefix_cache_hit_rate", pool_id="pool_a") == 0.0

        # Second request with identical prefix increases prefix_cache_hit_rate strictly inside (0.0, 1.0]
        resp2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "pool_a",
                "messages": [{"role": "user", "content": shared_prefix + "Turn 2"}],
                "max_tokens": 16,
            },
        )
        assert resp2.status_code == 200
        after_second = (await client.get("/metrics")).text
        hit_rate = _extract_prom_value(after_second, "nki_box_prefix_cache_hit_rate", pool_id="pool_a")
        assert 0.0 < hit_rate <= 1.0


# --- 2. Gateway Security: NKI_BOX_API_KEY, /internal/drain Auth, Duplicate X-Request-Id & Queue Leak ---


def test_gateway_api_key_enforcement_bearer_and_x_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """When NKI_BOX_API_KEY is set, all /v1/* inference endpoints require Bearer or x-api-key."""
    stack = _load_stack("canonical_10_4_2.yaml")
    app = create_gateway_app(stack, mode="sim")

    monkeypatch.setenv("NKI_BOX_API_KEY", "test-secret-key-012")
    with TestClient(app) as client:
        # Health and metrics remain accessible
        assert client.get("/healthz").status_code == 200
        assert client.get("/metrics").status_code == 200

        # Unauthenticated or wrong key -> 401
        assert client.get("/v1/models").status_code == 401
        assert (
            client.post(
                "/v1/chat/completions",
                json={"model": "pool_b", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/v1/messages",
                headers={"x-api-key": "wrong-key"},
                json={"model": "pool_b", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code
            == 401
        )

        # Valid Authorization: Bearer -> 200
        assert (
            client.get("/v1/models", headers={"Authorization": "Bearer test-secret-key-012"}).status_code
            == 200
        )
        assert (
            client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer test-secret-key-012"},
                json={"model": "pool_b", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code
            == 200
        )

        # Valid x-api-key -> 200
        assert (
            client.post(
                "/v1/messages",
                headers={"x-api-key": "test-secret-key-012"},
                json={"model": "pool_b", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/v1/messages/count_tokens",
                headers={"x-api-key": "test-secret-key-012"},
                json={"model": "pool_b", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code
            == 200
        )


@pytest.mark.asyncio
async def test_internal_drain_fail_closed_remote_and_hmac_token_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /internal/drain must block remote callers when unconfigured and enforce HMAC/token when set."""
    stack = _load_stack("canonical_10_4_2.yaml")
    app = create_gateway_app(stack, mode="sim")

    monkeypatch.delenv("NKI_BOX_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("NKI_BOX_DRAIN_TOKEN", raising=False)
    monkeypatch.delenv("NKI_BOX_API_KEY", raising=False)

    # 1. Remote client with no token configured -> fail-closed 403
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("203.0.113.42", 54321)),
        base_url="http://gateway",
    ) as remote_client:
        resp_remote = await remote_client.post("/internal/drain", json={"drain_timeout_sec": 90})
        assert resp_remote.status_code == 403

    # 2. Reverse-proxied non-loopback X-Forwarded-For with no token -> fail-closed 403
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 54321)),
        base_url="http://gateway",
    ) as local_client:
        resp_fwd = await local_client.post(
            "/internal/drain",
            headers={"X-Forwarded-For": "198.51.100.10"},
            json={"drain_timeout_sec": 90},
        )
        assert resp_fwd.status_code == 403

        # 3. Configure NKI_BOX_WORKER_TOKEN -> unauthenticated loopback rejected with 401
        secret = "drain-hmac-unit-secret"
        monkeypatch.setenv("NKI_BOX_WORKER_TOKEN", secret)
        resp_unauth = await local_client.post("/internal/drain", json={"drain_timeout_sec": 90})
        assert resp_unauth.status_code == 401

        # 4. Valid HMAC signature -> 200 (and exact replay rejected with 401)
        body_bytes = json.dumps({"drain_timeout_sec": 60}).encode("utf-8")
        ts = int(time.time())
        sig = "sha256=" + hmac.new(
            secret.encode("utf-8"),
            f"{ts}.".encode() + body_bytes,
            hashlib.sha256,
        ).hexdigest()
        hmac_headers = {
            "Content-Type": "application/json",
            "X-NKI-Timestamp": str(ts),
            "X-NKI-Signature": sig,
        }
        resp_hmac = await local_client.post("/internal/drain", content=body_bytes, headers=hmac_headers)
        assert resp_hmac.status_code == 200
        assert resp_hmac.json()["status"] == "draining"
        resp_replay = await local_client.post("/internal/drain", content=body_bytes, headers=hmac_headers)
        assert resp_replay.status_code == 401

        # 5. Valid X-Internal-Token -> 200
        app.state.gateway.end_drain()
        resp_hdr = await local_client.post(
            "/internal/drain",
            headers={"X-Internal-Token": secret},
            json={"drain_timeout_sec": 90},
        )
        assert resp_hdr.status_code == 200


@pytest.mark.asyncio
async def test_duplicate_x_request_id_concurrent_requests_never_500() -> None:
    """Two concurrent requests with identical client X-Request-Id must both return 200 cleanly."""
    gate = asyncio.Event()
    in_flight = 0

    class ConcurrentBarrierRunner:
        async def stream(
            self,
            request: CanonicalInferenceRequest,
            pool: PoolConfig,
        ) -> AsyncIterator[CanonicalStreamChunk]:
            nonlocal in_flight
            in_flight += 1
            if in_flight >= 2:
                gate.set()
            yield StreamStart(
                request_id=request.request_id,
                model_alias=pool.model_id,
                backend="trn2-sim",
                pool_id=pool.pool_id,
                input_tokens=8,
            )
            await asyncio.wait_for(gate.wait(), timeout=2.0)
            yield BlockStart(index=0, block_type="text")
            yield TextDelta(index=0, text="concurrent-ok")
            yield BlockStop(index=0)
            yield StreamEnd(stop_reason="end_turn", usage=TokenUsage(input_tokens=8, output_tokens=1))

    stack = _load_stack("canonical_10_4_2.yaml")
    app = create_gateway_app(stack, mode="sim", backend_runner=ConcurrentBarrierRunner())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://gateway",
    ) as client:
        dup_headers = {"X-Request-Id": "client-dup-id-999"}
        payload = {"model": "pool_b", "messages": [{"role": "user", "content": "ping"}]}
        r1, r2 = await asyncio.gather(
            client.post("/v1/chat/completions", headers=dup_headers, json=payload),
            client.post("/v1/chat/completions", headers=dup_headers, json=payload),
        )
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r1.headers["x-nki-request-id"] == "client-dup-id-999"
        assert r2.headers["x-nki-request-id"] == "client-dup-id-999"
        assert app.state.gateway.scheduler.in_flight_count == 0


def test_pipeline_scheduler_prefill_queue_does_not_leak() -> None:
    """Completing requests without calling interleave_step() must never leak _prefill_queue."""
    sched = MicroBatchPipelineScheduler(
        pp_degree=5,
        min_microbatches=5,
        chunked_prefill_tokens=1024,
        max_concurrent_slots=32,
    )
    for idx in range(500):
        req_id = f"req-{idx}"
        sched.admit(req_id, prompt_tokens=2048, pool_id="pool_a")
        sched.complete(req_id)

    assert sched.in_flight_count == 0
    assert len(sched._prefill_queue) == 0  # noqa: SLF001


# --- 3. Fail-Closed Silicon Mode, Telemetry Profile Derivation, Pool C DP=8 & CLI Flags ---


def test_create_gateway_app_silicon_mode_fails_closed_without_runner() -> None:
    """mode='silicon' without backend_runner must raise RuntimeError (never silent sim fallback)."""
    stack = _load_stack("canonical_10_4_2.yaml")
    with pytest.raises(RuntimeError, match="requires a real Neuron BackendRunner"):
        create_gateway_app(stack, mode="silicon")

    class DummySiliconRunner:
        async def stream(
            self,
            request: CanonicalInferenceRequest,
            pool: PoolConfig,
        ) -> AsyncIterator[CanonicalStreamChunk]:
            yield StreamStart(
                request_id=request.request_id,
                model_alias=pool.model_id,
                backend="trn2-local",
                pool_id=pool.pool_id,
                kernel_engine="nki-native",
                input_tokens=4,
            )
            yield StreamEnd(stop_reason="end_turn", usage=TokenUsage(input_tokens=4, output_tokens=0))

    silicon_app = create_gateway_app(stack, mode="silicon", backend_runner=DummySiliconRunner())
    assert silicon_app.state.gateway.mode == "silicon"
    assert silicon_app.state.gateway.telemetry._chip_telemetry_provider is not None  # noqa: SLF001

    # mode="simulate" alias cleanly runs DeterministicSimRunner
    sim_app = create_gateway_app(stack, mode="simulate")
    assert sim_app.state.gateway.mode == "sim"


def test_telemetry_derives_specs_from_active_hardware_profile() -> None:
    """Telemetry must derive HBM/LNC/vCPU/DDR5 from active HardwareProfile (no hardcoded trn2 specs)."""
    trn1_stack = StackConfig(
        metadata=StackMetadata(name="trn1-dev", preset=PresetKind.DEV_SINGLE_CHIP_TRN1),
        hardware=HardwareStackSection(instance_type="trn1.2xlarge", lnc_config=1),
        pools=[
            PoolConfig(
                pool_id="pool_dev",
                role=PoolRole.SHARED_ACCEL_SANDBOX,
                model_id="llama-3.2-3b",
                hf_repo="meta-llama/Llama-3.2-3B",
                quant_format=QuantFormat.BF16,
                chips=1,
                tp=2,
                pp=1,
                dp=1,
                weights_gib_override=6.0,
            )
        ],
    )
    app = create_gateway_app(trn1_stack, mode="sim")
    with TestClient(app) as client:
        tel = client.get("/v1/telemetry").json()
        assert len(tel["chips"]) == 1
        assert tel["chips"][0]["hbm_total_gib"] == 32.0
        assert tel["chips"][0]["lnc_utilization_pct"] == [None, None]
        assert tel["host_hub"]["vcpus_total"] == 8
        assert tel["host_hub"]["ddr5_total_gib"] == 32.0

    trn3_hw = load_hardware_profile("trn3_profile")
    trn3_plan = solve_stack(_load_stack("canonical_10_4_2.yaml"), hw=trn3_hw, strict=True)
    collector = NeuronTelemetryCollector(hardware_profile=trn3_hw)
    frames = collector.collect(trn3_plan, mode="sim")
    assert len(frames) == 16
    assert all(f.hbm_total_gib == 128.0 for f in frames)


def test_solver_respects_canonical_pool_c_tp1_dp8() -> None:
    """Pool C with chips=2, tp=1, dp=8 must solve as tp=1, dp=8 (NOT silently overwritten to tp=8, dp=1)."""
    stack = _load_stack("canonical_10_4_2.yaml")
    plan = solve_stack(stack, strict=True)
    assert plan.is_valid
    assert all(plan.invariants_verified.values())

    pool_c = next(slc for slc in plan.slices if slc.pool_id == "pool_c")
    assert pool_c.tp_degree == 1
    assert pool_c.pp_degree == 1
    assert pool_c.dp_degree == 8
    assert pool_c.visible_cores_env == "24-31"
    assert pool_c.total_hbm_gib == 192.0
    assert len(pool_c.stages[0].lnc_ids) == 8
    assert len(pool_c.stages[0].tp_replica_group) == 1


def test_cli_kernel_policy_env_and_pool_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NKI_KERNEL_POLICY, NKI_BOX_USE_PATCH=0|1, and single-pool --pool filtering."""
    monkeypatch.delenv("NKI_KERNEL_POLICY", raising=False)
    monkeypatch.delenv("NKI_BOX_USE_PATCH", raising=False)
    assert resolve_kernel_policy_override(None) is None

    monkeypatch.setenv("NKI_BOX_USE_PATCH", "0")
    assert resolve_kernel_policy_override(None) == KernelPolicy.FALLBACK_ONLY
    monkeypatch.setenv("NKI_BOX_USE_PATCH", "1")
    assert resolve_kernel_policy_override(None) == KernelPolicy.NKI_FIRST

    monkeypatch.setenv("NKI_KERNEL_POLICY", "nki_strict")
    assert resolve_kernel_policy_override(None) == KernelPolicy.NKI_STRICT
    # Explicit CLI flag overrides env vars
    assert resolve_kernel_policy_override(KernelPolicy.FALLBACK_ONLY) == KernelPolicy.FALLBACK_ONLY

    # Pool filter serves exclusively pool_c while preserving its Torus slice (24-31, tp=1, dp=8)
    stack = _load_stack("canonical_10_4_2.yaml")
    app = create_gateway_app(stack, mode="sim", pool_filter="pool_c")
    with TestClient(app) as client:
        models = [m["id"] for m in client.get("/v1/models").json()["data"]]
        assert models == ["auto", "bge-m3-bf16"]
        topo = client.get("/v1/topology").json()
        assert len(topo["slices"]) == 1
        assert topo["slices"][0]["pool_id"] == "pool_c"
        assert topo["slices"][0]["tp"] == 1
        assert topo["slices"][0]["dp"] == 8
        metrics_text = client.get("/metrics").text
        assert 'pool_id="pool_c"' in metrics_text
        assert 'pool_id="pool_a"' not in metrics_text

    # CLI rejects invalid --pool cleanly with exit code 2
    runner = CliRunner()
    bad = runner.invoke(
        cli_app,
        ["up", str(STACKS_DIR / "canonical_10_4_2.yaml"), "--simulate", "--pool", "nonexistent"],
    )
    assert bad.exit_code == 2


# --- 4. NKI Kernel Silicon Safety Guards ---


def test_nki_kernel_trn2_fp8_240_clamp_and_divisibility_guards() -> None:
    """Verify TRN2_FP8_E4M3_MAX=240.0 scaling, tile divisibility guards, and zero-denom attention clamp."""
    assert TRN2_FP8_E4M3_MAX == 240.0

    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 3.0, size=(16, 128)).astype(np.float32)
    w = np.ones((128,), dtype=np.float32)
    ref = reference_fused_rmsnorm_quant(x, w, mode="fp8_e4m3")
    max_norm = np.max(np.abs(ref.normalized_fp32), axis=-1)
    np.testing.assert_allclose(ref.scales, np.maximum(max_norm / 240.0, 1e-12), rtol=1e-5, atol=1e-6)

    # Divisibility guards across all 3 kernels
    with pytest.raises(ValueError, match="divisible"):
        validate_rmsnorm_quant_shapes(130, 256)
    with pytest.raises(ValueError, match="divisible"):
        validate_trn2_mxfp4_gemm_shapes(64, 130, 128, use_fp8_double_row=False)
    with pytest.raises(ValueError, match="even K"):
        validate_trn2_mxfp4_gemm_shapes(64, 129, 128, use_fp8_double_row=True)
    with pytest.raises(ValueError, match="divisible"):
        validate_trn2_mxfp4_gemm_shapes(64, 128, 300, use_fp8_double_row=False)
    with pytest.raises(ValueError, match="divisible"):
        validate_flash_attn_gqa_shapes(4, 2, 64, 130, 128, kv_block_size=64)
    with pytest.raises(ValueError, match="divisible"):
        validate_flash_attn_gqa_shapes(4, 2, 64, 64, 100, kv_block_size=64)

    # Verify kernel source code enforces TRN2_FP8_E4M3_MAX clamp and reciprocal eps clamp
    norm_src = inspect.getsource(norm_mod._define_fused_rmsnorm_quant_nki_kernel)  # noqa: SLF001
    assert "TRN2_FP8_E4M3_MAX" in norm_src
    assert "FP8_E4M3FN_MAX" not in norm_src
    assert "nl.minimum" in norm_src and "nl.maximum" in norm_src

    attn_src = inspect.getsource(attn_mod._define_flash_attn_nki_kernel)  # noqa: SLF001
    assert "l_safe" in attn_src
    assert "nisa.reciprocal(dst=inv_l, data=l_safe)" in attn_src


# --- 5. nki-box export-mesh CLI & Schema Compliance ---


@pytest.mark.parametrize(
    "stack_file",
    [
        "canonical_10_4_2.yaml",
        "multi_8_8_deepseek_glm54.yaml",
        "flagship_tp64.yaml",
        "multi_8_4_4.yaml",
        "multi_16x1_qwen4.yaml",
    ],
)
def test_export_mesh_standalone_and_fragment_all_stacks(
    stack_file: str,
    tmp_path: Path,
) -> None:
    """Verify `nki-box export-mesh` produces schema-compliant standalone MeshConfig & node fragment."""
    runner = CliRunner()
    out_full = tmp_path / f"{stack_file}.mesh.yaml"
    res_full = runner.invoke(
        cli_app,
        [
            "export-mesh",
            str(STACKS_DIR / stack_file),
            "--node-id",
            "aws-trn2-01",
            "--tailscale-ip",
            "100.64.30.1",
            "--cost-tier",
            "spot_burst",
            "--output",
            str(out_full),
        ],
    )
    assert res_full.exit_code == 0, res_full.output
    doc = yaml.safe_load(out_full.read_text(encoding="utf-8"))

    assert doc["apiVersion"] == "magic-box-mesh/v1"
    assert doc["kind"] == "MeshConfig"
    assert SLUG_RE.match(doc["metadata"]["name"])
    assert SLUG_RE.match(doc["metadata"]["cluster_id"])
    assert doc["metadata"]["environment"] in {"production", "staging", "dev", "gate1_mock"}
    assert doc["network"]["mode"] == "tailscale"
    assert doc["routing"]["weights"]["w_queue"] > doc["routing"]["weights"]["w_cache"]

    node = doc["nodes"][0]
    assert node["vendor"] == "aws_neuron"
    assert node["sku"] == "trn2.48xlarge"
    assert node["arch"] == "trn2_ncv3"
    assert node["hbm_gib_per_device"] == 96.0
    assert node["hypervisor"]["kind"] == "nki-magic-box"
    assert doc["fabric_domains"][0]["interconnect_kind"] == "neuronlink_v3_torus_4x4"
    assert doc["fabric_domains"][0]["collective_stack"] == "ncc_neuronlink"

    seen_endpoints: set[str] = set()
    seen_cores: set[int] = set()
    for pool in doc["pools"]:
        assert SLUG_RE.match(pool["pool_id"])
        assert pool["engine"] == "nxdi_custom"
        assert pool["patch_env_var"] == "NKI_KERNEL_POLICY"
        if pool["weight_dtype"] == "mxfp4":
            assert pool["require_native_quant"] is False
        elif pool["weight_dtype"] in ("fp8_e4m3", "bf16"):
            assert pool["require_native_quant"] is True
        for slc in pool["slices"]:
            assert SLUG_RE.match(slc["slice_id"])
            assert slc["endpoint"] not in seen_endpoints
            seen_endpoints.add(slc["endpoint"])
            assert slc["health_path"] == "/readyz"
            assert slc["metrics_path"] == "/metrics"
            assert slc["telemetry_adapter"] == "nki_gateway_prometheus"
            hs = slc["hardware_slice"]
            assert hs["kind"] == "aws_trn2_lnc"
            par = slc["parallelism"]
            slice_lncs = hs["chips"] * 4
            assert par["tp"] * par["pp"] * par["dp"] <= slice_lncs
            # Parse visible_lnc_cores and ensure disjointness across slices
            for part in hs["visible_lnc_cores"].split(","):
                if "-" in part:
                    lo, hi = (int(x) for x in part.split("-", 1))
                    cores = range(lo, hi + 1)
                else:
                    cores = range(int(part), int(part) + 1)
                for c in cores:
                    assert c not in seen_cores
                    seen_cores.add(c)

    # Also test --fragment mode
    res_frag = runner.invoke(
        cli_app,
        [
            "export-mesh",
            str(STACKS_DIR / stack_file),
            "--node-id",
            "aws-trn2-01",
            "--fragment",
        ],
    )
    assert res_frag.exit_code == 0, res_frag.output
    frag = yaml.safe_load(res_frag.stdout)
    assert frag["schema_version"] == "magic-box-node/v1"
    assert set(frag.keys()) == {"schema_version", "fabric_domains", "nodes", "pools", "models"}


def test_export_mesh_trn1_and_trn3_profiles() -> None:
    """Verify export-mesh emits exact hardware.go SKUs/interconnects for trn1.2xlarge & trn3.48xlarge."""
    trn1_stack = StackConfig(
        metadata=StackMetadata(name="dev-trn1", preset=PresetKind.DEV_SINGLE_CHIP_TRN1),
        hardware=HardwareStackSection(instance_type="trn1.2xlarge", lnc_config=1),
        pools=[
            PoolConfig(
                pool_id="dev_pool",
                role=PoolRole.SHARED_ACCEL_SANDBOX,
                model_id="llama-3.2-3b",
                hf_repo="meta-llama/Llama-3.2-3B",
                quant_format=QuantFormat.BF16,
                chips=1,
                tp=2,
                pp=1,
                dp=1,
                weights_gib_override=6.0,
            )
        ],
    )
    doc_trn1 = build_mesh_export_document(trn1_stack, node_id="aws-trn1-dev")
    assert doc_trn1["metadata"]["environment"] == "dev"
    assert doc_trn1["nodes"][0]["sku"] == "trn1.2xlarge"
    assert doc_trn1["nodes"][0]["arch"] == "trn1_ncv2"
    assert doc_trn1["nodes"][0]["hbm_gib_per_device"] == 32.0
    assert doc_trn1["fabric_domains"][0]["interconnect_kind"] == "local_pcie"

    trn3_stack = _load_stack("canonical_10_4_2.yaml").model_copy(
        update={
            "hardware": HardwareStackSection(instance_type="trn3.48xlarge", lnc_config=2),
        }
    )
    doc_trn3 = build_mesh_export_document(
        trn3_stack,
        hw=load_hardware_profile("trn3_profile"),
        node_id="aws-trn3-01",
    )
    assert doc_trn3["nodes"][0]["sku"] == "trn3.48xlarge"
    assert doc_trn3["nodes"][0]["arch"] == "trn3_ncv4"
    assert doc_trn3["nodes"][0]["hbm_gib_per_device"] == 128.0
    assert doc_trn3["fabric_domains"][0]["interconnect_kind"] == "neuronlink_v4_torus_4x4"
    ergo_pool = next(p for p in doc_trn3["pools"] if p["weight_dtype"] == "mxfp4")
    assert ergo_pool["require_native_quant"] is True


# --- 6. Gate-2 AWS Infra, Supply-Chain & Version Hygiene ---


def test_gate2_aws_infra_supply_chain_and_version_sync() -> None:
    """Verify Gate-2 AWS Spot fixes, supply-chain pins, cache key defaults, and 0.1.2 version sync."""
    spot_svc = (REPO_ROOT / "infra/aws/us-east-2/nki-spot-watcher.service").read_text(encoding="utf-8")
    assert "http://127.0.0.1:8000/internal/drain" in spot_svc
    assert "/v1/internal/spot/drain" not in spot_svc

    launch_sh = (REPO_ROOT / "scripts/ops/launch_gate2_spot.sh").read_text(encoding="utf-8")
    assert "{Key=Project,Value=nki-magic-box}" in launch_sh

    main_tf = (REPO_ROOT / "infra/aws/us-east-2/main.tf").read_text(encoding="utf-8")
    assert "from_port   = 53" in main_tf
    assert "from_port   = 123" in main_tf
    assert "from_port   = 80" in main_tf
    assert 'resource "aws_cloudwatch_log_resource_policy" "spot_itn_events"' in main_tf
    assert '"events.amazonaws.com"' in main_tf

    dockerfile = (REPO_ROOT / "control_plane/deploy/aws_ecs/Dockerfile").read_text(encoding="utf-8")
    assert (
        "FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d"
        in dockerfile
    )
    assert "pydantic==2.14.4" in dockerfile
    assert "fastapi==0.169.1" in dockerfile

    ecs_task = json.loads(
        (REPO_ROOT / "control_plane/deploy/aws_ecs/ecs_task_def.json").read_text(encoding="utf-8")
    )
    image_ref = ecs_task["containerDefinitions"][0]["image"]
    assert ":latest" not in image_ref
    assert ":v0.1.2-gate1" in image_ref

    # Version sync across package, gateway, control plane, dashboard
    assert __version__ == "0.1.2"
    dash_pkg = json.loads((REPO_ROOT / "dashboard/package.json").read_text(encoding="utf-8"))
    assert dash_pkg["version"] == "0.1.2"

    stack = _load_stack("canonical_10_4_2.yaml")
    gw_app = create_gateway_app(stack, mode="sim")
    assert gw_app.version == "0.1.2"

    cp_src = str(REPO_ROOT / "control_plane" / "src")
    if cp_src not in sys.path:
        sys.path.insert(0, cp_src)
    from core.router import create_control_plane_app

    cp_app = create_control_plane_app(stack, worker_token="test-token")
    assert cp_app.version == "0.1.2"

    # Key builder defaults updated from stale 2.22.0 / 0.3.0
    desc = NeffCacheDescriptor(model_id="ergo-1.1t-mxfp4", tp_degree=8)
    assert desc.neuron_compiler_version != "2.22.0"
    assert desc.nki_sdk_version != "0.3.0"
