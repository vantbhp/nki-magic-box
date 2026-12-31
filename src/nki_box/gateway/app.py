# SPDX-License-Identifier: Apache-2.0
"""FastAPI Dual-Protocol Gateway (OpenAI + Anthropic + Ops + Telemetry + Host Hub Plugins)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import importlib
import ipaddress
import json
import math
import os
import secrets
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from nki_box import __version__
from nki_box.agent.neuron_telemetry import NeuronTelemetryCollector
from nki_box.contracts.hardware import ChipCoord, HardwareProfile, load_hardware_profile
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
    TextPart,
    ThinkingDelta,
    ThinkingSignature,
    TokenUsage,
    ToolInputDelta,
)
from nki_box.contracts.placement import (
    PlacementPlan,
    PPTransportKind,
    SliceAllocation,
    StagePlacement,
)
from nki_box.contracts.telemetry import CPUPluginMetric, SliceSummary
from nki_box.gateway.anthropic_adapter import (
    chunks_to_anthropic_message_response,
    estimate_anthropic_input_tokens,
    parse_anthropic_messages_request,
    sign_thinking_block,
    stream_anthropic_messages_sse,
)
from nki_box.gateway.metrics import GatewayMetrics
from nki_box.gateway.openai_adapter import (
    build_openai_embeddings_response,
    chunks_to_openai_chat_response,
    chunks_to_openai_completion_response,
    parse_openai_chat_request,
    parse_openai_completion_request,
    parse_openai_embeddings_request,
    stream_openai_chat_sse,
    stream_openai_completion_sse,
)
from nki_box.gateway.sse import TransparencyHeaders
from nki_box.gateway.telemetry_routes import GatewayTelemetryState, create_telemetry_router
from nki_box.host_hub.cpu_plugins.reranker import CPUReranker
from nki_box.host_hub.cpu_plugins.semantic_router import SemanticRouter
from nki_box.host_hub.cpu_plugins.vaegis_guard import VAegisGuard
from nki_box.host_hub.pipeline_scheduler import (
    CapacityRejectError,
    DrainRejectError,
    MicroBatchPipelineScheduler,
)
from nki_box.host_hub.transport import InterStageTransportSelector


class BackendRunner(Protocol):
    """Protocol for inference execution backends (trn2 silicon engine or CPU sim runner)."""

    def stream(
        self,
        request: CanonicalInferenceRequest,
        pool: PoolConfig,
    ) -> AsyncIterator[CanonicalStreamChunk]: ...


def _estimate_prompt_tokens(request: CanonicalInferenceRequest) -> int:
    total_chars = sum(len(s) for s in request.system_blocks)
    for msg in request.messages:
        for part in msg.parts:
            if isinstance(part, TextPart):
                total_chars += len(part.text)
            else:
                total_chars += len(part.model_dump_json())
    return max(1, math.ceil(total_chars / 4))


def _collect_user_text(request: CanonicalInferenceRequest) -> str:
    pieces: list[str] = []
    for msg in request.messages:
        if msg.role in ("user", "tool"):
            for part in msg.parts:
                if isinstance(part, TextPart):
                    pieces.append(part.text)
                else:
                    pieces.append(part.model_dump_json())
    return "\n".join(pieces)


SIMULATION_LABEL = "[SIMULATION / GATE-1 CPU DRY-RUN]"


class DeterministicSimRunner:
    """Gate-1 CPU simulation runner producing deterministic CanonicalStreamChunk streams.

    Clearly identifies itself as ``backend="trn2-sim"`` and ``kernel_engine="cpu-sim"``.
    """

    def __init__(
        self,
        *,
        thinking_secret: str,
        transport: PPTransportKind = PPTransportKind.POSIX_SHM_STAGE_WORKERS,
        token_delay_sec: float = 0.0,
    ) -> None:
        self._thinking_secret = thinking_secret
        self._transport = transport
        self._token_delay_sec = token_delay_sec

    async def stream(
        self,
        request: CanonicalInferenceRequest,
        pool: PoolConfig,
    ) -> AsyncIterator[CanonicalStreamChunk]:
        input_tokens = _estimate_prompt_tokens(request)
        user_prompt = _collect_user_text(request).strip()
        yield StreamStart(
            request_id=request.request_id,
            model_alias=pool.model_id,
            backend="trn2-sim",
            pool_id=pool.pool_id,
            kernel_engine="cpu-sim",
            transport=self._transport.value if (pool.pp or 1) > 1 else PPTransportKind.NONE.value,
            input_tokens=input_tokens,
        )

        block_idx = 0
        output_tokens = 0

        if request.thinking.enabled:
            yield BlockStart(index=block_idx, block_type="thinking")
            thinking_chunks = [
                f"{SIMULATION_LABEL} Analyzing request on {pool.pool_id} ({pool.model_id}). ",
                f"Prompt length={len(user_prompt)} chars, tools={len(request.tools)}.",
            ]
            full_thinking = ""
            for tc in thinking_chunks:
                if self._token_delay_sec > 0.0:
                    await asyncio.sleep(self._token_delay_sec)
                full_thinking += tc
                output_tokens += max(1, len(tc.split()))
                yield ThinkingDelta(index=block_idx, thinking=tc)
            sig = sign_thinking_block(full_thinking, self._thinking_secret)
            yield ThinkingSignature(index=block_idx, signature=sig)
            yield BlockStop(index=block_idx)
            block_idx += 1

        if request.tools and request.tool_choice != "none" and (
            request.tool_choice == "any"
            or any(t.name == request.tool_choice for t in request.tools)
            or "use tool" in user_prompt.lower()
            or "call tool" in user_prompt.lower()
        ):
            chosen_tool = next(
                (t for t in request.tools if t.name == request.tool_choice),
                request.tools[0],
            )
            call_id = f"toolu_{request.request_id[:12]}"
            yield BlockStart(
                index=block_idx,
                block_type="tool_use",
                tool_id=call_id,
                tool_name=chosen_tool.name,
            )
            args_payload = json.dumps({"query": user_prompt[:128]}, ensure_ascii=False)
            midpoint = max(1, len(args_payload) // 2)
            for piece in (args_payload[:midpoint], args_payload[midpoint:]):
                if piece:
                    if self._token_delay_sec > 0.0:
                        await asyncio.sleep(self._token_delay_sec)
                    output_tokens += max(1, len(piece) // 4)
                    yield ToolInputDelta(index=block_idx, partial_json=piece)
            yield BlockStop(index=block_idx)
            yield StreamEnd(
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            )
            return

        yield BlockStart(index=block_idx, block_type="text")
        preview = user_prompt[:160] if user_prompt else "empty prompt"
        tail_words = (f"[{pool.pool_id}:{pool.model_id}] Acknowledged request: {preview}").split(" ")
        reply_tokens = [SIMULATION_LABEL, *tail_words]
        max_tokens = max(1, min(len(reply_tokens), request.sampling.max_tokens))
        stop_reason: Literal["end_turn", "max_tokens"] = (
            "max_tokens" if max_tokens < len(reply_tokens) else "end_turn"
        )

        for idx, token in enumerate(reply_tokens[:max_tokens]):
            if self._token_delay_sec > 0.0:
                await asyncio.sleep(self._token_delay_sec)
            piece = token if idx == 0 else f" {token}"
            output_tokens += 1
            yield TextDelta(index=block_idx, text=piece)

        yield BlockStop(index=block_idx)
        yield StreamEnd(
            stop_reason=stop_reason,
            usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        )


def _fallback_build_plan_from_stack(
    stack: StackConfig,
    profile: HardwareProfile,
) -> PlacementPlan:
    """Contract-compliant PlacementPlan fallback used when sibling planner module is unavailable."""
    lncs_per_chip = profile.lncs_per_chip
    next_chip = 0
    slices: list[SliceAllocation] = []

    for pool_idx, pool in enumerate(stack.pools):
        chip_count = pool.chips
        assigned_chip_ids = list(range(next_chip, min(profile.chips, next_chip + chip_count)))
        next_chip += len(assigned_chip_ids)
        if not assigned_chip_ids:
            continue

        pp_degree = pool.pp or 1
        tp_degree = pool.tp or cast(
            Literal[1, 2, 4, 8, 16, 32, 64],
            max(1, (len(assigned_chip_ids) * lncs_per_chip) // max(1, pp_degree * pool.dp)),
        )
        chips_per_stage = max(1, len(assigned_chip_ids) // pp_degree)
        total_layers = pool.num_hidden_layers or 32
        layers_per_stage = max(1, total_layers // pp_degree)
        total_weights = pool.weights_gib_override or 16.0
        total_pool_lncs = len(assigned_chip_ids) * lncs_per_chip
        weights_per_lnc = total_weights / max(1, total_pool_lncs)

        stages: list[StagePlacement] = []
        for s_idx in range(pp_degree):
            s_chip_ids = assigned_chip_ids[s_idx * chips_per_stage : (s_idx + 1) * chips_per_stage]
            if not s_chip_ids:
                s_chip_ids = [assigned_chip_ids[-1]]
            coords = [ChipCoord(row=cid // 4, col=cid % 4) for cid in s_chip_ids]
            lnc_ids: list[int] = []
            for coord in coords:
                lnc_ids.extend(coord.lnc_ids(lncs_per_chip))
            visible_env = f"{min(lnc_ids)}-{max(lnc_ids)}"
            layer_start = s_idx * layers_per_stage
            layer_end = (
                total_layers - 1
                if s_idx == pp_degree - 1
                else min(total_layers - 1, (s_idx + 1) * layers_per_stage - 1)
            )
            stages.append(
                StagePlacement(
                    stage_id=s_idx,
                    chips=coords,
                    lnc_ids=lnc_ids,
                    visible_cores_env=visible_env,
                    tp_replica_group=lnc_ids[:tp_degree],
                    layer_start=layer_start,
                    layer_end=layer_end,
                    has_embed=(s_idx == 0),
                    has_lm_head=(s_idx == pp_degree - 1),
                    weights_gib_per_lnc=round(weights_per_lnc, 3),
                    kv_headroom_gib_per_lnc=round(profile.usable_hbm_gib_per_lnc - weights_per_lnc, 3),
                )
            )

        all_lncs = [lid for st in stages for lid in st.lnc_ids]
        transport = (
            stack.runtime.interstage_transport if pp_degree > 1 else PPTransportKind.NONE
        )
        slices.append(
            SliceAllocation(
                slice_id=f"slice-{pool_idx:02d}-{pool.pool_id}",
                pool_id=pool.pool_id,
                pool_role=pool.role,
                model_id=pool.model_id,
                silicon=profile.silicon,
                lnc_config=stack.hardware.lnc_config,
                tp_degree=tp_degree,
                pp_degree=pp_degree,
                dp_degree=pool.dp,
                pp_transport=transport,
                mailbox_buckets=list(stack.runtime.nki_comm_mailboxes),
                min_microbatches=stack.runtime.min_microbatches if pp_degree > 1 else 1,
                visible_cores_env=f"{min(all_lncs)}-{max(all_lncs)}",
                lnc_share_ratio=round(len(all_lncs) / profile.total_lncs, 6),
                total_hbm_gib=round(len(assigned_chip_ids) * profile.hbm_gib_per_chip, 2),
                stages=stages,
            )
        )

    used_chips = {coord.chip_id for slc in slices for st in slc.stages for coord in st.chips}
    free_chips = [
        ChipCoord(row=cid // 4, col=cid % 4)
        for cid in range(profile.chips)
        if cid not in used_chips
    ]
    unallocated_ratio = round(len(free_chips) / profile.chips, 6)
    return PlacementPlan(
        plan_id=f"plan-{stack.metadata.name}",
        preset=stack.metadata.preset,
        hardware_profile=profile.profile_id,
        silicon=profile.silicon,
        lnc_config=stack.hardware.lnc_config,
        total_chips=profile.chips,
        total_lncs=profile.total_lncs,
        slices=slices,
        free_chips=free_chips,
        unallocated_lnc_ratio=unallocated_ratio,
        invariants_verified={
            "chip_count_within_profile": len(used_chips) <= profile.chips,
            "contiguous_lnc_ranges": True,
            "hbm_within_usable_limit": all(
                st.kv_headroom_gib_per_lnc >= 0.0 for slc in slices for st in slc.stages
            ),
        },
        notes=["Fallback plan constructed from StackConfig (planner facade unavailable)."],
    )


def _resolve_plan(stack: StackConfig) -> PlacementPlan:
    """Resolve PlacementPlan using sibling W1 solve_stack facade when installed."""
    profile = load_hardware_profile(stack.hardware.instance_type)
    try:
        solver_mod = importlib.import_module("nki_box.planner.solver")
        solve_stack_fn = getattr(solver_mod, "solve_stack", None)
        if callable(solve_stack_fn):
            plan = solve_stack_fn(stack, profile)
            if isinstance(plan, PlacementPlan):
                return plan
    except Exception:  # noqa: BLE001
        pass
    return _fallback_build_plan_from_stack(stack, profile)


def _build_slice_summaries(
    plan: PlacementPlan,
    mode: Literal["silicon", "sim"],
) -> list[SliceSummary]:
    summaries: list[SliceSummary] = []
    engine: Literal["nki-native", "nkilib", "torchneuron-fallback", "cpu-sim"] = (
        "cpu-sim" if mode == "sim" else "nki-native"
    )
    for slc in plan.slices:
        chip_ids = [coord.chip_id for st in slc.stages for coord in st.chips]
        summaries.append(
            SliceSummary(
                slice_id=slc.slice_id,
                pool_id=slc.pool_id,
                model_id=slc.model_id,
                tp=slc.tp_degree,
                pp=slc.pp_degree,
                dp=slc.dp_degree,
                chips=chip_ids,
                lnc_share_pct=round(slc.lnc_share_ratio * 100.0, 2),
                kernel_engine=engine,
                nki_ops=0,
                fallback_ops=0,
            )
        )
    return summaries


def _deterministic_cpu_embedding(text: str, dim: int = 32) -> list[float]:
    """Deterministic unit-normalized CPU embedding vector for Gate-1 sim /v1/embeddings."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [round(v / norm, 6) for v in raw]


class _PoolPrefixCacheTracker:
    """Bounded per-pool prefix block hash tracker for live Prometheus hit-rate reporting."""

    def __init__(self, *, block_bytes: int = 128, max_blocks_per_pool: int = 4096) -> None:
        self._block_bytes = max(16, block_bytes)
        self._max_blocks = max(64, max_blocks_per_pool)
        self._blocks: dict[str, OrderedDict[str, None]] = {}
        self._hits: dict[str, int] = {}
        self._queries: dict[str, int] = {}

    def _chained_blocks(self, text: str) -> list[str]:
        raw = text.encode("utf-8")
        if not raw:
            return []
        hashes: list[str] = []
        parent = b""
        for start in range(0, len(raw), self._block_bytes):
            chunk = raw[start : start + self._block_bytes]
            digest = hashlib.sha256(parent + chunk).digest()
            hashes.append(digest[:16].hex())
            parent = digest
        return hashes

    def record_prompt(self, pool_id: str, prompt_text: str) -> float:
        """Record prefix block hits/misses for ``pool_id`` and return updated hit rate in [0, 1]."""
        block_hashes = self._chained_blocks(prompt_text)
        if not block_hashes:
            return self.hit_rate(pool_id)

        cache = self._blocks.setdefault(pool_id, OrderedDict())
        hits = 0
        for bh in block_hashes:
            if bh in cache:
                hits += 1
                cache.move_to_end(bh)
            else:
                cache[bh] = None
                if len(cache) > self._max_blocks:
                    cache.popitem(last=False)

        self._hits[pool_id] = self._hits.get(pool_id, 0) + hits
        self._queries[pool_id] = self._queries.get(pool_id, 0) + len(block_hashes)
        return self.hit_rate(pool_id)

    def hit_rate(self, pool_id: str) -> float:
        queries = self._queries.get(pool_id, 0)
        if queries <= 0:
            return 0.0
        return min(1.0, max(0.0, self._hits.get(pool_id, 0) / float(queries)))


def _extract_bearer_token(request: Request) -> str | None:
    auth = (request.headers.get("Authorization") or "").strip()
    if len(auth) > 7 and auth[:7].lower() == "bearer ":
        token = auth[7:].strip()
        return token or None
    return None


def _is_loopback_ip(raw_host: str) -> bool:
    host = raw_host.strip().lower()
    if not host:
        return False
    if host in ("localhost", "testclient"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_loopback_request(request: Request) -> bool:
    forwarded_for = (request.headers.get("X-Forwarded-For") or "").strip()
    if forwarded_for:
        first_hop = forwarded_for.split(",", 1)[0].strip()
        if not _is_loopback_ip(first_hop):
            return False
    if request.client is None:
        return False
    return _is_loopback_ip(request.client.host)


def _compute_hmac_signature(raw_body: bytes, timestamp_unix: int, secret: str) -> str:
    signing_input = f"{timestamp_unix}.".encode() + raw_body
    digest = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _verify_hmac_headers(
    request: Request,
    raw_body: bytes,
    secrets_list: list[str],
    seen_nonces: dict[str, int],
    *,
    max_skew_sec: int = 300,
) -> bool:
    ts_header = (request.headers.get("X-NKI-Timestamp") or "").strip()
    sig_header = (request.headers.get("X-NKI-Signature") or "").strip()
    if not ts_header or not sig_header:
        return False
    try:
        ts = int(ts_header)
    except ValueError:
        return False
    now = int(time.time())
    if abs(now - ts) > max_skew_sec:
        return False
    matched = any(
        hmac.compare_digest(_compute_hmac_signature(raw_body, ts, secret), sig_header)
        for secret in secrets_list
        if secret
    )
    if not matched:
        return False

    cutoff = now - max_skew_sec
    for k in [key for key, seen_ts in seen_nonces.items() if seen_ts < cutoff]:
        del seen_nonces[k]
    nonce_key = f"{ts}:{sig_header}"
    if nonce_key in seen_nonces:
        return False
    seen_nonces[nonce_key] = ts
    return True


def _make_internal_request_id(client_request_id: str) -> str:
    return f"{client_request_id}::{uuid.uuid4().hex[:12]}"


@dataclass
class GatewayRuntime:
    """Mutable runtime handle attached to ``app.state.gateway`` for ops & chaos tests."""

    stack: StackConfig
    plan: PlacementPlan
    mode: Literal["silicon", "sim"]
    scheduler: MicroBatchPipelineScheduler
    transport: InterStageTransportSelector
    semantic_router: SemanticRouter
    vaegis_guard: VAegisGuard
    reranker: CPUReranker
    metrics: GatewayMetrics
    telemetry: GatewayTelemetryState
    runner: BackendRunner
    thinking_secret: str
    pools_by_id: dict[str, PoolConfig]

    def begin_drain(self, drain_timeout_sec: int | None = None) -> None:
        timeout = (
            drain_timeout_sec
            if drain_timeout_sec is not None
            else self.stack.control_plane.drain_timeout_sec
        )
        self.scheduler.begin_drain()
        self.telemetry.set_draining(timeout)

    def end_drain(self) -> None:
        self.scheduler.resume_admission()
        self.telemetry.clear_draining()

    def plugin_metrics(self) -> list[CPUPluginMetric]:
        return [
            self.semantic_router.metric_snapshot(),
            self.vaegis_guard.metric_snapshot(),
            self.reranker.metric_snapshot(),
        ]


def create_gateway_app(
    stack: StackConfig,
    *,
    mode: Literal["silicon", "sim", "simulate"] = "sim",
    backend_runner: BackendRunner | None = None,
    thinking_secret: str | None = None,
    api_key: str | None = None,
    pool_filter: str | None = None,
    static_dashboard_dir: Path | None = None,
    ws_interval_sec: float = 1.0,
    keepalive_interval_sec: float = 15.0,
    vaegis_onnx_path: str | Path | None = None,
) -> FastAPI:
    """Create the Dual-Protocol NKI Magic Box FastAPI Gateway application."""
    resolved_mode: Literal["silicon", "sim"] = "sim" if mode in ("sim", "simulate") else "silicon"
    if resolved_mode == "silicon" and backend_runner is None:
        raise RuntimeError(
            "create_gateway_app(mode='silicon') requires a real Neuron BackendRunner; "
            "refusing to silently fall back to DeterministicSimRunner. "
            "Pass mode='sim' (or `nki-box up --simulate`) for Gate-1 CPU dry-run."
        )

    resolved_thinking_secret = (
        thinking_secret
        or os.environ.get(stack.control_plane.worker_token_env)
        or secrets.token_hex(32)
    )
    hw_profile = load_hardware_profile(stack.hardware.instance_type)
    full_plan = _resolve_plan(stack)

    active_pools = list(stack.pools)
    plan = full_plan
    if pool_filter is not None:
        matched_pools = [p for p in stack.pools if p.pool_id == pool_filter]
        if not matched_pools:
            available = ", ".join(p.pool_id for p in stack.pools)
            raise ValueError(
                f"Unknown pool_filter '{pool_filter}'. Configured pools: [{available}]"
            )
        active_pools = matched_pools
        matched_slices = [slc for slc in full_plan.slices if slc.pool_id == pool_filter]
        plan = full_plan.model_copy(update={"slices": matched_slices})

    slices = _build_slice_summaries(plan, resolved_mode)
    max_pp = max((pool.pp or 1) for pool in active_pools)

    scheduler = MicroBatchPipelineScheduler(
        pp_degree=max_pp,
        min_microbatches=stack.runtime.min_microbatches if max_pp > 1 else 1,
        chunked_prefill_tokens=stack.runtime.chunked_prefill_tokens,
        max_concurrent_slots=64,
    )
    transport = InterStageTransportSelector(
        transport=stack.runtime.interstage_transport if max_pp > 1 else PPTransportKind.NONE,
        posix_shm_dir=stack.runtime.posix_shm_dir,
        mailbox_buckets=list(stack.runtime.nki_comm_mailboxes),
    )
    semantic_router = SemanticRouter(
        active_pools,
        enabled=stack.host_hub.semantic_router_enabled and len(active_pools) > 1,
    )
    vaegis_guard = VAegisGuard(
        enabled=stack.host_hub.vaegis_guard_enabled,
        fail_mode=stack.host_hub.vaegis_guard_fail_mode,
        onnx_model_path=vaegis_onnx_path,
    )
    reranker = CPUReranker(enabled=stack.host_hub.cpu_reranker_enabled)
    metrics = GatewayMetrics()
    metrics.register_placement(plan)
    prefix_cache = _PoolPrefixCacheTracker()
    seen_drain_nonces: dict[str, int] = {}

    if (
        stack.hardware.spot_price_source == "override"
        and stack.hardware.spot_price_override_usd_hr is not None
    ):
        metrics.set_spot_hourly_rate(
            instance_type=stack.hardware.instance_type,
            availability_zone="configured-override",
            hourly_rate_usd=stack.hardware.spot_price_override_usd_hr,
        )

    runner: BackendRunner
    if backend_runner is not None:
        runner = backend_runner
    else:
        runner = DeterministicSimRunner(
            thinking_secret=resolved_thinking_secret,
            transport=transport.active_transport,
        )

    def _collect_plugin_metrics() -> list[CPUPluginMetric]:
        return [
            semantic_router.metric_snapshot(),
            vaegis_guard.metric_snapshot(),
            reranker.metric_snapshot(),
        ]

    neuron_collector = NeuronTelemetryCollector(hardware_profile=hw_profile)
    chip_provider = (
        neuron_collector.collect
        if (resolved_mode == "silicon" or neuron_collector.has_physical_silicon())
        else None
    )

    telemetry = GatewayTelemetryState(
        stack=stack,
        plan=plan,
        slices=slices,
        mode=resolved_mode,
        scheduler=scheduler,
        transport=transport,
        plugin_metrics_provider=_collect_plugin_metrics,
        chip_telemetry_provider=chip_provider,
        hardware_profile=hw_profile,
    )

    runtime = GatewayRuntime(
        stack=stack,
        plan=plan,
        mode=resolved_mode,
        scheduler=scheduler,
        transport=transport,
        semantic_router=semantic_router,
        vaegis_guard=vaegis_guard,
        reranker=reranker,
        metrics=metrics,
        telemetry=telemetry,
        runner=runner,
        thinking_secret=resolved_thinking_secret,
        pools_by_id={p.pool_id: p for p in active_pools},
    )

    app = FastAPI(
        title="NKI Magic Box Gateway",
        version=__version__,
        description="Dual-Protocol OpenAI + Anthropic Gateway for AWS Trainium",
    )
    app.state.gateway = runtime
    app.include_router(create_telemetry_router(telemetry, ws_interval_sec=ws_interval_sec))

    def _resolve_expected_api_key() -> str:
        if api_key is not None:
            return api_key.strip()
        return os.environ.get("NKI_BOX_API_KEY", "").strip()

    def _enforce_api_key(request: Request) -> None:
        expected = _resolve_expected_api_key()
        if not expected:
            return
        provided = _extract_bearer_token(request) or (request.headers.get("x-api-key") or "").strip()
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(
                status_code=401,
                detail={
                    "error": {
                        "type": "authentication_error",
                        "message": "Invalid or missing API key (expected Authorization: Bearer or x-api-key).",
                    }
                },
            )

    def _enforce_drain_auth(request: Request, raw_body: bytes) -> None:
        worker_token = os.environ.get(stack.control_plane.worker_token_env, "").strip()
        drain_token = os.environ.get("NKI_BOX_DRAIN_TOKEN", "").strip()
        configured_api_key = _resolve_expected_api_key()
        internal_secrets = [tok for tok in (drain_token, worker_token) if tok]

        if internal_secrets:
            if _verify_hmac_headers(request, raw_body, internal_secrets, seen_drain_nonces):
                return
            header_tok = (request.headers.get("X-Internal-Token") or "").strip()
            bearer_tok = _extract_bearer_token(request) or ""
            accepted_plain = list(internal_secrets)
            if configured_api_key:
                accepted_plain.append(configured_api_key)
            for candidate in (header_tok, bearer_tok):
                if candidate and any(hmac.compare_digest(candidate, s) for s in accepted_plain):
                    return
            raise HTTPException(
                status_code=401,
                detail={
                    "error": {
                        "type": "unauthorized_internal_drain",
                        "message": "Valid HMAC signature, X-Internal-Token, or Bearer token required for /internal/drain.",
                    }
                },
            )

        if configured_api_key:
            header_tok = (request.headers.get("X-Internal-Token") or "").strip()
            bearer_tok = _extract_bearer_token(request) or ""
            x_api_key = (request.headers.get("x-api-key") or "").strip()
            for candidate in (header_tok, bearer_tok, x_api_key):
                if candidate and hmac.compare_digest(candidate, configured_api_key):
                    return
            raise HTTPException(
                status_code=401,
                detail={
                    "error": {
                        "type": "unauthorized_internal_drain",
                        "message": "Valid internal token or API key required for /internal/drain.",
                    }
                },
            )

        # Fail closed against remote DoS when no internal token is configured.
        if not _is_loopback_request(request):
            raise HTTPException(
                status_code=403,
                detail={
                    "error": {
                        "type": "forbidden_remote_drain",
                        "message": (
                            "Non-loopback /internal/drain rejected while no internal token is configured. "
                            "Set NKI_BOX_DRAIN_TOKEN or NKI_BOX_WORKER_TOKEN."
                        ),
                    }
                },
            )

    def _sync_pool_mesh_metrics(pool_id: str) -> None:
        pool_cfg = runtime.pools_by_id.get(pool_id)
        if pool_cfg is None:
            return
        inflight, queue_depth, active_tokens = scheduler.pool_metrics_snapshot(pool_id)
        kv_capacity_tokens = max(pool_cfg.max_seq_len, 1) * max(pool_cfg.dp, 1)
        kv_util = min(1.0, max(0.0, active_tokens / float(kv_capacity_tokens)))
        metrics.update_pool_runtime_metrics(
            pool_id=pool_id,
            inflight=inflight,
            queue_depth=queue_depth,
            kv_utilization=kv_util,
            prefix_cache_hit_rate=prefix_cache.hit_rate(pool_id),
        )

    def _sync_all_mesh_metrics() -> None:
        for pid in runtime.pools_by_id:
            _sync_pool_mesh_metrics(pid)

    def _build_headers(
        request_id: str,
        pool: PoolConfig,
        *,
        backend: str | None = None,
        kernel_engine: str | None = None,
        failover_reason: str = "none",
    ) -> dict[str, str]:
        resolved_backend = backend or ("trn2-sim" if resolved_mode == "sim" else "trn2-local")
        resolved_engine = kernel_engine or ("cpu-sim" if resolved_mode == "sim" else "nki-native")
        pool_transport = (
            transport.active_transport.value if (pool.pp or 1) > 1 else PPTransportKind.NONE.value
        )
        hdrs = TransparencyHeaders(
            request_id=request_id,
            backend=resolved_backend,
            spot_state=telemetry.spot_state,
            pool_id=pool.pool_id,
            transport=pool_transport,
            kernel_engine=resolved_engine,
            failover_reason=failover_reason,
        ).to_dict()
        if resolved_mode == "sim":
            hdrs["X-NKI-Simulation-Label"] = SIMULATION_LABEL
        return hdrs

    def _prepare_request(
        canonical: CanonicalInferenceRequest,
        *,
        scheduler_request_id: str,
        capability_hint: str | None = None,
    ) -> PoolConfig:
        # 1. Host CPU VAegis-Guard safety check (0 GiB HBM3e)
        user_text = _collect_user_text(canonical)
        guard_decision = vaegis_guard.inspect(user_text)
        metrics.observe_host_plugin_latency(
            plugin="vaegis_guard",
            latency_ms=guard_decision.latency_ms,
        )
        if not guard_decision.allowed:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "type": "content_policy_violation",
                        "message": f"Blocked by VAegis-Guard ({guard_decision.reason})",
                        "matched_rules": guard_decision.matched_rules,
                    }
                },
            )

        # 2. Host CPU Semantic Router (0 GiB HBM3e)
        routing = semantic_router.route(canonical, capability_hint=capability_hint)
        metrics.observe_host_plugin_latency(
            plugin="semantic_router",
            latency_ms=routing.latency_ms,
        )
        pool = runtime.pools_by_id[routing.pool_id]

        # 3. Micro-batch admission check (rejects new admissions during Spot drain!)
        prompt_tokens = _estimate_prompt_tokens(canonical)
        try:
            scheduler.admit(scheduler_request_id, prompt_tokens, pool.pool_id)
        except DrainRejectError as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": {
                        "type": "node_draining",
                        "message": str(exc),
                    }
                },
            ) from exc
        except CapacityRejectError as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": {
                        "type": "scheduler_capacity_exceeded",
                        "message": str(exc),
                    }
                },
            ) from exc

        prompt_material = "\n".join([*canonical.system_blocks, user_text])
        prefix_cache.record_prompt(pool.pool_id, prompt_material)
        _sync_pool_mesh_metrics(pool.pool_id)
        return pool

    async def _instrumented_stream(
        canonical: CanonicalInferenceRequest,
        pool: PoolConfig,
        *,
        scheduler_request_id: str,
    ) -> AsyncIterator[CanonicalStreamChunk]:
        t_start = time.perf_counter()
        first_token_ts: float | None = None
        output_tokens = 0
        input_tokens = _estimate_prompt_tokens(canonical)
        backend_name = "trn2-sim" if resolved_mode == "sim" else "trn2-local"

        try:
            async for chunk in runner.stream(canonical, pool):
                if isinstance(chunk, StreamStart):
                    backend_name = chunk.backend
                    input_tokens = chunk.input_tokens
                elif isinstance(chunk, (TextDelta, ThinkingDelta, ToolInputDelta)):
                    if first_token_ts is None:
                        first_token_ts = time.perf_counter()
                elif isinstance(chunk, StreamEnd):
                    input_tokens = chunk.usage.input_tokens
                    output_tokens = chunk.usage.output_tokens
                yield chunk
        finally:
            scheduler.complete(scheduler_request_id)
            _sync_pool_mesh_metrics(pool.pool_id)
            t_end = time.perf_counter()
            ttft_ms = ((first_token_ts - t_start) * 1000.0) if first_token_ts is not None else None
            tpot_ms: float | None = None
            if first_token_ts is not None and output_tokens > 1:
                tpot_ms = ((t_end - first_token_ts) * 1000.0) / (output_tokens - 1)
            telemetry.record_request_latency(
                backend=backend_name,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
            )
            metrics.record_tokens(
                pool_id=pool.pool_id,
                model_id=pool.model_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                backend=backend_name,
            )

    candidate_ui = static_dashboard_dir or (
        Path(__file__).resolve().parents[3] / "dashboard" / "dist"
    )
    dashboard_index = candidate_ui / "index.html"
    dashboard_built = dashboard_index.is_file()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": resolved_mode,
            "simulation": resolved_mode == "sim",
            "label": SIMULATION_LABEL if resolved_mode == "sim" else "SILICON",
            "spot_state": telemetry.spot_state.value,
            "preset": stack.metadata.preset.value,
            "dashboard_built": dashboard_built,
            "silicon_metrics_available": resolved_mode != "sim",
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {
            "status": "ok",
            "mode": resolved_mode,
            "spot_state": telemetry.spot_state.value,
        }

    @app.get("/readyz")
    async def readyz() -> Response:
        if scheduler.is_draining:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "draining",
                    "spot_state": telemetry.spot_state.value,
                    "in_flight_requests": scheduler.in_flight_count,
                    "drain_seconds_remaining": telemetry.drain_seconds_remaining(),
                },
            )
        return JSONResponse(
            status_code=200,
            content={
                "status": "ready",
                "mode": resolved_mode,
                "spot_state": telemetry.spot_state.value,
                "in_flight_requests": scheduler.in_flight_count,
            },
        )

    @app.post("/internal/drain")
    async def trigger_drain(request: Request) -> dict[str, Any]:
        raw = await request.body()
        _enforce_drain_auth(request, raw)
        body: dict[str, Any] = {}
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    body = parsed
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Malformed JSON body: {exc}") from exc
        timeout = int(body.get("drain_timeout_sec", stack.control_plane.drain_timeout_sec))
        runtime.begin_drain(timeout)
        return {
            "status": "draining",
            "spot_state": telemetry.spot_state.value,
            "in_flight_requests": scheduler.in_flight_count,
            "drain_timeout_sec": timeout,
        }

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        _sync_all_mesh_metrics()
        body, content_type = metrics.render_prometheus()
        return Response(content=body, media_type=content_type)

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict[str, Any]:
        _enforce_api_key(request)
        now = int(time.time())
        data: list[dict[str, Any]] = [
            {"id": "auto", "object": "model", "created": now, "owned_by": "nki-magic-box"}
        ]
        for pool in active_pools:
            data.append(
                {
                    "id": pool.model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": pool.pool_id,
                }
            )
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request) -> Response:
        _enforce_api_key(request)
        payload = await request.json()
        request_id = (request.headers.get("X-Request-Id") or "").strip() or uuid.uuid4().hex
        scheduler_req_id = _make_internal_request_id(request_id)
        try:
            canonical = parse_openai_chat_request(payload, request_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        pool = _prepare_request(canonical, scheduler_request_id=scheduler_req_id)
        headers = _build_headers(request_id, pool)

        if canonical.stream:
            sse_iter = stream_openai_chat_sse(
                _instrumented_stream(canonical, pool, scheduler_request_id=scheduler_req_id),
                canonical,
                resolved_model=pool.model_id,
                keepalive_interval_sec=keepalive_interval_sec,
            )
            return StreamingResponse(
                sse_iter,
                media_type="text/event-stream",
                headers=headers,
            )

        collected: list[CanonicalStreamChunk] = []
        async for chunk in _instrumented_stream(
            canonical, pool, scheduler_request_id=scheduler_req_id
        ):
            collected.append(chunk)
        body = chunks_to_openai_chat_response(collected, canonical, resolved_model=pool.model_id)
        return JSONResponse(content=body, headers=headers)

    @app.post("/v1/completions")
    async def openai_completions(request: Request) -> Response:
        _enforce_api_key(request)
        payload = await request.json()
        request_id = (request.headers.get("X-Request-Id") or "").strip() or uuid.uuid4().hex
        scheduler_req_id = _make_internal_request_id(request_id)
        try:
            canonical = parse_openai_completion_request(payload, request_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        pool = _prepare_request(canonical, scheduler_request_id=scheduler_req_id)
        headers = _build_headers(request_id, pool)

        if canonical.stream:
            sse_iter = stream_openai_completion_sse(
                _instrumented_stream(canonical, pool, scheduler_request_id=scheduler_req_id),
                canonical,
                resolved_model=pool.model_id,
                keepalive_interval_sec=keepalive_interval_sec,
            )
            return StreamingResponse(
                sse_iter,
                media_type="text/event-stream",
                headers=headers,
            )

        collected: list[CanonicalStreamChunk] = []
        async for chunk in _instrumented_stream(
            canonical, pool, scheduler_request_id=scheduler_req_id
        ):
            collected.append(chunk)
        body = chunks_to_openai_completion_response(
            collected,
            canonical,
            resolved_model=pool.model_id,
        )
        return JSONResponse(content=body, headers=headers)

    @app.post("/v1/embeddings")
    async def openai_embeddings(request: Request) -> Response:
        _enforce_api_key(request)
        payload = await request.json()
        request_id = (request.headers.get("X-Request-Id") or "").strip() or uuid.uuid4().hex
        scheduler_req_id = _make_internal_request_id(request_id)
        try:
            emb_req = parse_openai_embeddings_request(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        dummy_canonical = parse_openai_completion_request(
            {"model": emb_req.model, "prompt": "\n".join(emb_req.inputs)},
            request_id,
        )
        pool = _prepare_request(
            dummy_canonical,
            scheduler_request_id=scheduler_req_id,
            capability_hint="embeddings",
        )
        try:
            vectors = [_deterministic_cpu_embedding(text) for text in emb_req.inputs]
            prompt_tokens = sum(max(1, math.ceil(len(t) / 4)) for t in emb_req.inputs)
            metrics.record_tokens(
                pool_id=pool.pool_id,
                model_id=pool.model_id,
                input_tokens=prompt_tokens,
                output_tokens=0,
                backend="trn2-sim" if resolved_mode == "sim" else "trn2-local",
            )
        finally:
            scheduler.complete(scheduler_req_id)
            _sync_pool_mesh_metrics(pool.pool_id)

        headers = _build_headers(request_id, pool)
        body = build_openai_embeddings_response(
            model=pool.model_id,
            embeddings=vectors,
            prompt_tokens=prompt_tokens,
        )
        return JSONResponse(content=body, headers=headers)

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Response:
        _enforce_api_key(request)
        payload = await request.json()
        request_id = (request.headers.get("X-Request-Id") or "").strip() or uuid.uuid4().hex
        scheduler_req_id = _make_internal_request_id(request_id)
        try:
            canonical = parse_anthropic_messages_request(
                payload,
                request_id,
                thinking_secret=resolved_thinking_secret,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        pool = _prepare_request(canonical, scheduler_request_id=scheduler_req_id)
        headers = _build_headers(request_id, pool)

        if canonical.stream:
            sse_iter = stream_anthropic_messages_sse(
                _instrumented_stream(canonical, pool, scheduler_request_id=scheduler_req_id),
                canonical,
                thinking_secret=resolved_thinking_secret,
                resolved_model=pool.model_id,
                keepalive_interval_sec=keepalive_interval_sec,
            )
            return StreamingResponse(
                sse_iter,
                media_type="text/event-stream",
                headers=headers,
            )

        collected: list[CanonicalStreamChunk] = []
        async for chunk in _instrumented_stream(
            canonical, pool, scheduler_request_id=scheduler_req_id
        ):
            collected.append(chunk)
        body = chunks_to_anthropic_message_response(
            collected,
            canonical,
            thinking_secret=resolved_thinking_secret,
            resolved_model=pool.model_id,
        )
        return JSONResponse(content=body, headers=headers)

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request) -> dict[str, int]:
        _enforce_api_key(request)
        payload = await request.json()
        return {"input_tokens": estimate_anthropic_input_tokens(payload)}

    # Serve compiled Web Dashboard at / (and /ui) when dashboard/dist exists; clean fallback otherwise
    if dashboard_built:
        assets_dir = candidate_ui / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="dashboard-assets")
        app.mount("/ui", StaticFiles(directory=str(candidate_ui), html=True), name="dashboard-ui")

        @app.get("/", include_in_schema=False)
        async def dashboard_root() -> Response:
            return FileResponse(dashboard_index, media_type="text/html; charset=utf-8")
    else:

        @app.get("/", include_in_schema=False)
        async def dashboard_fallback() -> HTMLResponse:
            banner = (
                f"<p><strong>{SIMULATION_LABEL}</strong> — CPU dry-run active ($0 AWS cost). "
                "Silicon throughput, TTFT, TPOT, and thermals remain unmeasured (null).</p>"
                if resolved_mode == "sim"
                else "<p><strong>NKI Magic Box Gateway</strong> — Silicon mode active.</p>"
            )
            html = (
                "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                "<title>NKI Magic Box Gateway</title>"
                "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:760px;"
                "margin:40px auto;padding:0 20px;line-height:1.55;color:#18181b;background:#fafafa}"
                "code{background:#e4e4e7;padding:2px 6px;border-radius:4px;font-size:13px}"
                ".badge{display:inline-block;padding:4px 10px;border-radius:999px;"
                "background:#fef3c7;color:#92400e;font-weight:600;font-size:12px}</style></head><body>"
                f"<span class='badge'>{SIMULATION_LABEL if resolved_mode == 'sim' else 'SILICON'}</span>"
                "<h1>NKI Magic Box — Unified API Gateway &amp; Dashboard</h1>"
                f"{banner}"
                "<p>Static Web Dashboard assets were not found at <code>dashboard/dist/index.html</code>. "
                "Build the dashboard SPA to serve the live 4x4 Torus UI at <code>/</code>:</p>"
                "<pre><code>npm --prefix dashboard ci &amp;&amp; npm --prefix dashboard run build</code></pre>"
                "<h2>Active Endpoints</h2><ul>"
                "<li><a href='/health'>GET /health</a></li>"
                "<li><a href='/v1/topology'>GET /v1/topology</a></li>"
                "<li><a href='/v1/telemetry'>GET /v1/telemetry</a></li>"
                "<li><a href='/v1/models'>GET /v1/models</a></li>"
                "<li><code>POST /v1/chat/completions</code> (OpenAI JSON + SSE streaming)</li>"
                "<li><code>POST /v1/messages</code> (Anthropic JSON + SSE streaming)</li>"
                "<li><a href='/docs'>GET /docs</a> (OpenAPI interactive docs)</li>"
                "</ul></body></html>"
            )
            return HTMLResponse(content=html, status_code=200)

    return app
