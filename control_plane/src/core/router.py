# SPDX-License-Identifier: Apache-2.0
"""Layer 3A External Control Plane FastAPI Router: Spot Failover, PII Firewall, Overflow Bridge."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from core.budget_guard import FlappingCircuitBreaker, OverflowBudgetGuard
from core.circuit_breaker import AllProvidersUnavailableError, OverflowCascade
from core.overflow_adapters import (
    BedrockOverflowAdapter,
    OpenRouterOverflowAdapter,
    OverflowAdapter,
    OverflowProviderError,
)
from core.pii_firewall import PIIFirewall, PIIFirewallError, PIIVault, StreamingPIIUnmasker
from core.state_machine import SpotStateMachine, WebhookAuthError, WebhookVerifier
from core.telemetry_hub import ControlPlaneTelemetryHub, create_cp_telemetry_router
from nki_box import __version__
from nki_box.contracts.ir import (
    BlockStart,
    BlockStop,
    CanonicalInferenceRequest,
    CanonicalMessage,
    CanonicalStreamChunk,
    CanonicalToolDef,
    ContentPart,
    PoolConfig,
    SamplingParams,
    StackConfig,
    StreamEnd,
    StreamError,
    StreamStart,
    TextDelta,
    TextPart,
    ThinkingConfig,
    ThinkingDelta,
    ThinkingPart,
    ThinkingSignature,
    TokenUsage,
    ToolCallPart,
    ToolInputDelta,
    ToolResultPart,
)
from nki_box.contracts.telemetry import HydrationProgress, SpotState


class PrimaryBackendError(RuntimeError):
    """Raised when the primary trn2 node fails before emitting the first content token."""


class PrimaryBackendClient(Protocol):
    """Protocol for forwarding requests to the primary trn2 Spot Gateway."""

    def stream(
        self,
        request: CanonicalInferenceRequest,
        pool: PoolConfig,
    ) -> AsyncIterator[CanonicalStreamChunk]: ...


class HTTPPrimaryBackendClient:
    """Forwards CanonicalInferenceRequest to a live trn2 Gateway over HTTP SSE."""

    def __init__(
        self,
        *,
        base_url: str,
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float = 95.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._http_client = http_client
        self.timeout_sec = timeout_sec

    async def stream(
        self,
        request: CanonicalInferenceRequest,
        pool: PoolConfig,
    ) -> AsyncIterator[CanonicalStreamChunk]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": blk} for blk in request.system_blocks
        ]
        for msg in request.messages:
            text = "\n".join(p.text for p in msg.parts if isinstance(p, TextPart))
            messages.append({"role": "user" if msg.role == "tool" else msg.role, "content": text})

        payload: dict[str, Any] = {
            "model": pool.model_id,
            "messages": messages,
            "temperature": request.sampling.temperature,
            "top_p": request.sampling.top_p,
            "max_tokens": request.sampling.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if request.thinking.enabled:
            payload["thinking"] = {
                "type": "enabled",
                "budget_tokens": request.thinking.budget_tokens or 1024,
            }

        client = self._http_client or httpx.AsyncClient(timeout=self.timeout_sec)
        close_after = self._http_client is None
        input_tokens = max(1, math.ceil(len(json.dumps(messages)) / 4))
        output_tokens = 0
        try:
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers={"X-Request-Id": request.request_id},
            ) as resp:
                if resp.status_code >= 500:
                    raise PrimaryBackendError(f"Primary trn2 returned HTTP {resp.status_code}")
                if resp.status_code >= 400:
                    detail = (await resp.aread()).decode("utf-8", errors="ignore")
                    raise HTTPException(status_code=resp.status_code, detail=detail)

                backend_hdr = resp.headers.get("X-NKI-Backend", "trn2-local")
                engine_hdr = resp.headers.get("X-NKI-Kernel-Engine", "nki-native")
                transport_hdr = resp.headers.get("X-NKI-Transport", "none")

                yield StreamStart(
                    request_id=request.request_id,
                    model_alias=pool.model_id,
                    backend=backend_hdr,
                    pool_id=pool.pool_id,
                    kernel_engine=engine_hdr,
                    transport=transport_hdr,
                    input_tokens=input_tokens,
                )

                text_block_open = False
                thinking_block_open = False
                block_idx = 0

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        chunk_obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage = chunk_obj.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            input_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            output_tokens = int(usage["completion_tokens"])

                    choices = chunk_obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    reasoning = delta.get("reasoning_content")
                    if isinstance(reasoning, str) and reasoning:
                        if not thinking_block_open:
                            thinking_block_open = True
                            yield BlockStart(index=block_idx, block_type="thinking")
                        output_tokens += max(1, len(reasoning.split()))
                        yield ThinkingDelta(index=block_idx, thinking=reasoning)
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        if thinking_block_open:
                            thinking_block_open = False
                            yield BlockStop(index=block_idx)
                            block_idx += 1
                        if not text_block_open:
                            text_block_open = True
                            yield BlockStart(index=block_idx, block_type="text")
                        output_tokens += max(1, len(content.split()))
                        yield TextDelta(index=block_idx, text=content)

                if thinking_block_open:
                    yield BlockStop(index=block_idx)
                    block_idx += 1
                if text_block_open:
                    yield BlockStop(index=block_idx)

                yield StreamEnd(
                    stop_reason="end_turn",
                    usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
                )
        except (httpx.HTTPError, PrimaryBackendError) as exc:
            raise PrimaryBackendError(str(exc)) from exc
        finally:
            if close_after:
                await client.aclose()


def _sign_thinking(text: str, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), text.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"nkibox-sig-v1:{digest}"


def _format_sse(data: str, event: str | None = None) -> str:
    lines: list[str] = []
    if event is not None:
        lines.append(f"event: {event}")
    for line in data.splitlines() or [""]:
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


def _parse_openai_payload(payload: dict[str, Any], request_id: str) -> CanonicalInferenceRequest:
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("OpenAI chat request requires a non-empty 'messages' list")

    system_blocks: list[str] = []
    messages: list[CanonicalMessage] = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        if role in ("system", "developer"):
            if text:
                system_blocks.append(text)
            continue
        if role == "tool":
            messages.append(
                CanonicalMessage(
                    role="tool",
                    parts=[ToolResultPart(tool_use_id=str(msg.get("tool_call_id", "call_0")), content=text)],
                )
            )
            continue
        canonical_role: Literal["user", "assistant"] = (
            "assistant" if role == "assistant" else "user"
        )
        messages.append(CanonicalMessage(role=canonical_role, parts=[TextPart(text=text)]))

    raw_thinking = payload.get("thinking")
    thinking_enabled = isinstance(raw_thinking, dict) and raw_thinking.get("type") == "enabled"
    budget = (
        int(raw_thinking["budget_tokens"])
        if isinstance(raw_thinking, dict)
        and thinking_enabled
        and raw_thinking.get("budget_tokens") is not None
        else None
    )
    stream_options = payload.get("stream_options")
    include_usage = True
    if isinstance(stream_options, dict) and "include_usage" in stream_options:
        include_usage = bool(stream_options["include_usage"])

    return CanonicalInferenceRequest(
        request_id=request_id,
        source_protocol="openai_chat",
        model_alias=str(payload.get("model", "auto")),
        system_blocks=system_blocks,
        messages=messages,
        sampling=SamplingParams(
            temperature=float(payload.get("temperature", 0.7)),
            top_p=float(payload.get("top_p", 1.0)),
            max_tokens=max(1, int(payload.get("max_tokens", 1024))),
        ),
        thinking=ThinkingConfig(enabled=thinking_enabled, budget_tokens=budget),
        stream=bool(payload.get("stream", False)),
        include_usage=include_usage,
    )


def _parse_anthropic_payload(payload: dict[str, Any], request_id: str) -> CanonicalInferenceRequest:
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("Anthropic messages request requires a non-empty 'messages' list")

    raw_system = payload.get("system")
    system_blocks: list[str] = []
    if isinstance(raw_system, str) and raw_system:
        system_blocks.append(raw_system)
    elif isinstance(raw_system, list):
        for blk in raw_system:
            if isinstance(blk, dict) and blk.get("type") == "text":
                system_blocks.append(str(blk.get("text", "")))

    messages: list[CanonicalMessage] = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        role_raw = str(msg.get("role", "user"))
        role: Literal["user", "assistant"] = "assistant" if role_raw == "assistant" else "user"
        raw_content = msg.get("content", "")
        parts: list[ContentPart] = []
        if isinstance(raw_content, str):
            parts.append(TextPart(text=raw_content))
        elif isinstance(raw_content, list):
            for blk in raw_content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    parts.append(TextPart(text=str(blk.get("text", ""))))
                elif btype == "thinking":
                    parts.append(
                        ThinkingPart(
                            thinking=str(blk.get("thinking", "")),
                            signature=str(blk.get("signature", "")),
                        )
                    )
                elif btype == "tool_use":
                    parts.append(
                        ToolCallPart(
                            id=str(blk.get("id", "toolu_0")),
                            name=str(blk.get("name", "")),
                            arguments_json=json.dumps(blk.get("input", {})),
                        )
                    )
                elif btype == "tool_result":
                    parts.append(
                        ToolResultPart(
                            tool_use_id=str(blk.get("tool_use_id", "toolu_0")),
                            content=str(blk.get("content", "")),
                            is_error=bool(blk.get("is_error", False)),
                        )
                    )
        if not parts:
            parts.append(TextPart(text=""))
        messages.append(CanonicalMessage(role=role, parts=parts))

    tools: list[CanonicalToolDef] = []
    raw_tools = payload.get("tools")
    if isinstance(raw_tools, list):
        for item in raw_tools:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                tools.append(
                    CanonicalToolDef(
                        name=item["name"],
                        description=str(item.get("description", "")),
                        input_schema=item.get("input_schema") or {},
                    )
                )

    raw_thinking = payload.get("thinking")
    thinking_enabled = isinstance(raw_thinking, dict) and raw_thinking.get("type") == "enabled"
    budget = (
        int(raw_thinking["budget_tokens"])
        if isinstance(raw_thinking, dict)
        and thinking_enabled
        and raw_thinking.get("budget_tokens") is not None
        else None
    )

    return CanonicalInferenceRequest(
        request_id=request_id,
        source_protocol="anthropic_messages",
        model_alias=str(payload.get("model", "auto")),
        system_blocks=system_blocks,
        messages=messages,
        tools=tools,
        sampling=SamplingParams(
            temperature=float(payload.get("temperature", 0.7)),
            top_p=float(payload.get("top_p", 1.0)),
            max_tokens=max(1, int(payload.get("max_tokens", 1024))),
        ),
        thinking=ThinkingConfig(enabled=thinking_enabled, budget_tokens=budget),
        stream=bool(payload.get("stream", False)),
        include_usage=True,
    )


async def _unmask_overflow_chunks(
    source: AsyncIterator[CanonicalStreamChunk],
    vault: PIIVault,
) -> AsyncIterator[CanonicalStreamChunk]:
    """Losslessly unmask PII placeholders across streaming chunk boundaries."""
    text_unmaskers: dict[int, StreamingPIIUnmasker] = {}
    thinking_unmaskers: dict[int, StreamingPIIUnmasker] = {}

    async for chunk in source:
        if isinstance(chunk, TextDelta):
            unmasker = text_unmaskers.setdefault(chunk.index, StreamingPIIUnmasker(vault))
            out_text = unmasker.feed(chunk.text)
            if out_text:
                yield TextDelta(index=chunk.index, text=out_text)
        elif isinstance(chunk, ThinkingDelta):
            unmasker = thinking_unmaskers.setdefault(chunk.index, StreamingPIIUnmasker(vault))
            out_think = unmasker.feed(chunk.thinking)
            if out_think:
                yield ThinkingDelta(index=chunk.index, thinking=out_think)
        elif isinstance(chunk, BlockStop):
            t_unm = text_unmaskers.pop(chunk.index, None)
            if t_unm is not None:
                rem = t_unm.flush()
                if rem:
                    yield TextDelta(index=chunk.index, text=rem)
            th_unm = thinking_unmaskers.pop(chunk.index, None)
            if th_unm is not None:
                rem = th_unm.flush()
                if rem:
                    yield ThinkingDelta(index=chunk.index, thinking=rem)
            yield chunk
        else:
            yield chunk


@dataclass
class ControlPlaneRuntime:
    """Mutable runtime handle exposed on ``app.state.control_plane`` for ops & chaos tests."""

    stack: StackConfig
    fsm: SpotStateMachine
    verifier: WebhookVerifier
    pii_firewall: PIIFirewall
    budget_guard: OverflowBudgetGuard
    flapping_breaker: FlappingCircuitBreaker
    cascade: OverflowCascade
    telemetry: ControlPlaneTelemetryHub
    overflow_adapters: dict[str, OverflowAdapter]
    primary_client: PrimaryBackendClient | None
    thinking_secret: str


@dataclass(frozen=True)
class PreparedStream:
    """Resolved execution stream with verified first-chunk availability and response headers."""

    chunks: AsyncIterator[CanonicalStreamChunk]
    headers: dict[str, str]
    resolved_model: str
    backend: str
    is_primary: bool


def create_control_plane_app(
    stack: StackConfig,
    *,
    worker_token: str | None = None,
    primary_client: PrimaryBackendClient | None = None,
    overflow_adapters: dict[str, OverflowAdapter] | None = None,
    initial_spot_state: SpotState = SpotState.WARM_SPOT,
    instance_id: str | None = "i-trn2-primary-01",
    estimated_cost_per_overflow_request_usd: float = 0.02,
    ws_interval_sec: float = 1.0,
    thinking_secret: str | None = None,
) -> FastAPI:
    """Build the Layer 3A External Control Plane FastAPI app (runs OUTSIDE Spot)."""
    resolved_worker_token = (
        worker_token
        or os.environ.get(stack.control_plane.worker_token_env)
        or secrets.token_hex(32)
    )
    resolved_thinking_secret = thinking_secret or resolved_worker_token

    fsm = SpotStateMachine(
        initial_state=initial_spot_state,
        instance_id=instance_id,
        drain_timeout_sec=stack.control_plane.drain_timeout_sec,
        heartbeat_interval_sec=stack.control_plane.heartbeat_interval_sec,
    )
    verifier = WebhookVerifier(resolved_worker_token)
    pii_firewall = PIIFirewall(fail_closed=stack.overflow.pii_firewall_fail_closed)
    budget_guard = OverflowBudgetGuard(
        cap_usd_per_min=stack.overflow.budget_cap_usd_per_min,
        cap_usd_per_day=stack.overflow.budget_cap_usd_per_day,
    )
    flapping_breaker = FlappingCircuitBreaker(max_reclaims=3, window_sec=3600.0)

    sorted_providers = sorted(stack.overflow.providers, key=lambda p: p.priority)
    provider_order: list[str] = [str(p.name) for p in sorted_providers] or ["bedrock", "openrouter"]
    cascade = OverflowCascade(provider_order=provider_order)

    adapters: dict[str, OverflowAdapter]
    if overflow_adapters is not None:
        adapters = dict(overflow_adapters)
    else:
        adapters = {}
        for pcfg in sorted_providers:
            if pcfg.name == "bedrock":
                adapters["bedrock"] = BedrockOverflowAdapter(region=pcfg.region or "us-east-2")
            elif pcfg.name == "openrouter":
                adapters["openrouter"] = OpenRouterOverflowAdapter(
                    api_key_env=pcfg.api_key_env or "OPENROUTER_API_KEY",
                    timeout_sec=float(pcfg.timeout_ms) / 1000.0,
                )

    telemetry = ControlPlaneTelemetryHub(
        fsm=fsm,
        budget_guard=budget_guard,
        flapping_breaker=flapping_breaker,
        mode="sim" if initial_spot_state == SpotState.SIMULATION else "silicon",
    )

    runtime = ControlPlaneRuntime(
        stack=stack,
        fsm=fsm,
        verifier=verifier,
        pii_firewall=pii_firewall,
        budget_guard=budget_guard,
        flapping_breaker=flapping_breaker,
        cascade=cascade,
        telemetry=telemetry,
        overflow_adapters=adapters,
        primary_client=primary_client,
        thinking_secret=resolved_thinking_secret,
    )

    app = FastAPI(
        title="NKI Magic Box External Control Plane (Layer 3A)",
        version=__version__,
    )
    app.state.control_plane = runtime
    app.include_router(create_cp_telemetry_router(telemetry, ws_interval_sec=ws_interval_sec))

    pools_by_id = {p.pool_id: p for p in stack.pools}
    pools_by_model = {p.model_id: p for p in stack.pools}

    def _select_pool(model_alias: str) -> PoolConfig:
        if model_alias in pools_by_id:
            return pools_by_id[model_alias]
        if model_alias in pools_by_model:
            return pools_by_model[model_alias]
        return stack.pools[0]

    def _overflow_model_for(pool: PoolConfig, provider: str) -> str:
        if provider == "bedrock" and pool.overflow_mapping.bedrock_model_id:
            return pool.overflow_mapping.bedrock_model_id
        if provider == "openrouter" and pool.overflow_mapping.openrouter_model_id:
            return pool.overflow_mapping.openrouter_model_id
        return pool.model_id

    def _make_headers(
        *,
        request_id: str,
        backend: str,
        pool: PoolConfig,
        kernel_engine: str,
        failover_reason: str,
    ) -> dict[str, str]:
        return {
            "X-NKI-Request-Id": request_id,
            "X-NKI-Backend": backend,
            "X-NKI-Spot-State": fsm.state.value,
            "X-NKI-Pool-Id": pool.pool_id,
            "X-NKI-Transport": (
                stack.runtime.interstage_transport.value
                if (pool.pp or 1) > 1 and backend.startswith("trn2")
                else "none"
            ),
            "X-NKI-Kernel-Engine": kernel_engine,
            "X-NKI-Failover-Reason": failover_reason,
        }

    async def _prime_iterator(
        iterator: AsyncIterator[CanonicalStreamChunk],
    ) -> tuple[list[CanonicalStreamChunk], AsyncIterator[CanonicalStreamChunk]]:
        """Pull chunks until the first content chunk (or StreamEnd) to support pre-first-token retry."""
        buffered: list[CanonicalStreamChunk] = []
        ait = iterator.__aiter__()
        while True:
            try:
                item = await ait.__anext__()
            except StopAsyncIteration:
                break
            buffered.append(item)
            if isinstance(item, (TextDelta, ThinkingDelta, ToolInputDelta, StreamEnd, StreamError)):
                break
        return buffered, ait

    async def _chain_buffered(
        buffered: list[CanonicalStreamChunk],
        rest: AsyncIterator[CanonicalStreamChunk],
        *,
        is_primary: bool,
        backend: str,
        t_start: float,
    ) -> AsyncIterator[CanonicalStreamChunk]:
        first_token_ts: float | None = None
        output_tokens = 0
        try:
            for item in buffered:
                if isinstance(item, (TextDelta, ThinkingDelta, ToolInputDelta)) and first_token_ts is None:
                    first_token_ts = time.perf_counter()
                elif isinstance(item, StreamEnd):
                    output_tokens = item.usage.output_tokens
                yield item
            async for item in rest:
                if isinstance(item, (TextDelta, ThinkingDelta, ToolInputDelta)) and first_token_ts is None:
                    first_token_ts = time.perf_counter()
                elif isinstance(item, StreamEnd):
                    output_tokens = item.usage.output_tokens
                yield item
        finally:
            if is_primary:
                telemetry.in_flight_primary = max(0, telemetry.in_flight_primary - 1)
                if fsm.state == SpotState.DRAINING_2MIN:
                    fsm.check_drain_completion(in_flight_requests=telemetry.in_flight_primary)
            else:
                telemetry.in_flight_overflow = max(0, telemetry.in_flight_overflow - 1)
            t_end = time.perf_counter()
            ttft_ms = ((first_token_ts - t_start) * 1000.0) if first_token_ts is not None else None
            tpot_ms = (
                ((t_end - first_token_ts) * 1000.0) / (output_tokens - 1)
                if first_token_ts is not None and output_tokens > 1
                else None
            )
            telemetry.record_completion(backend=backend, ttft_ms=ttft_ms, tpot_ms=tpot_ms)

    async def _prepare_overflow_stream(
        canonical: CanonicalInferenceRequest,
        pool: PoolConfig,
        *,
        failover_reason: str,
        t_start: float,
    ) -> PreparedStream:
        if not stack.overflow.enabled:
            raise HTTPException(status_code=503, detail="Overflow bridge is disabled")

        # 1. Fail-Closed PII Firewall redaction BEFORE touching external provider!
        try:
            redacted_req, vault = pii_firewall.redact_request(canonical)
        except PIIFirewallError as exc:
            raise HTTPException(
                status_code=503,
                detail={"error": {"type": "pii_firewall_fail_closed", "message": str(exc)}},
            ) from exc

        # 2. Real-time rolling 1-min & daily Budget Guard (HTTP 429 on 100% cap)
        budget = budget_guard.check_and_record(estimated_cost_per_overflow_request_usd)
        if not budget.allowed:
            raise HTTPException(
                status_code=429,
                detail={
                    "error": {
                        "type": "overflow_budget_exceeded",
                        "reason": budget.reason,
                        "spend_last_min_usd": budget.spend_last_min_usd,
                        "cap_per_min_usd": budget.cap_per_min_usd,
                    }
                },
            )

        # 3. Cascade through configured providers (bedrock -> openrouter -> 503)
        candidates = cascade.available_providers()
        if not candidates:
            raise HTTPException(
                status_code=503,
                detail={"error": {"type": "overflow_unavailable", "message": "All overflow circuit breakers OPEN"}},
            )

        last_err: Exception | None = None
        for provider_name in candidates:
            adapter = adapters.get(provider_name)
            if adapter is None:
                continue
            ov_model = _overflow_model_for(pool, provider_name)
            try:
                unmasked_iter = _unmask_overflow_chunks(
                    adapter.stream(redacted_req, ov_model),
                    vault,
                )
                buffered, rest = await _prime_iterator(unmasked_iter)
                cascade.record_success(provider_name)
                backend_name = f"overflow-{provider_name}"
                telemetry.in_flight_overflow += 1
                headers = _make_headers(
                    request_id=canonical.request_id,
                    backend=backend_name,
                    pool=pool,
                    kernel_engine="overflow-api",
                    failover_reason=failover_reason,
                )
                return PreparedStream(
                    chunks=_chain_buffered(
                        buffered,
                        rest,
                        is_primary=False,
                        backend=backend_name,
                        t_start=t_start,
                    ),
                    headers=headers,
                    resolved_model=ov_model,
                    backend=backend_name,
                    is_primary=False,
                )
            except (OverflowProviderError, Exception) as exc:  # noqa: BLE001
                cascade.record_failure(provider_name)
                last_err = exc
                continue

        raise HTTPException(
            status_code=503,
            detail={
                "error": {
                    "type": "all_overflow_providers_failed",
                    "message": str(last_err or AllProvidersUnavailableError("No provider succeeded")),
                }
            },
        )

    async def _route_and_prepare(canonical: CanonicalInferenceRequest) -> PreparedStream:
        t_start = time.perf_counter()
        pool = _select_pool(canonical.model_alias)
        fsm.check_heartbeat_timeout()

        # Primary path: only admit NEW requests onto trn2 when WARM_SPOT or SIMULATION.
        if fsm.should_route_new_to_primary() and runtime.primary_client is not None:
            try:
                buffered, rest = await _prime_iterator(
                    runtime.primary_client.stream(canonical, pool)
                )
                backend_name = "trn2-local"
                engine_name = "nki-native"
                for item in buffered:
                    if isinstance(item, StreamStart):
                        backend_name = item.backend
                        engine_name = item.kernel_engine
                        break
                # Stream is now pinned to primary trn2 until completion (zero mid-stream splicing!).
                telemetry.in_flight_primary += 1
                headers = _make_headers(
                    request_id=canonical.request_id,
                    backend=backend_name,
                    pool=pool,
                    kernel_engine=engine_name,
                    failover_reason="none",
                )
                return PreparedStream(
                    chunks=_chain_buffered(
                        buffered,
                        rest,
                        is_primary=True,
                        backend=backend_name,
                        t_start=t_start,
                    ),
                    headers=headers,
                    resolved_model=pool.model_id,
                    backend=backend_name,
                    is_primary=True,
                )
            except PrimaryBackendError:
                # Pre-first-token transparent retry -> seamlessly reroute to Overflow via PII Firewall!
                return await _prepare_overflow_stream(
                    canonical,
                    pool,
                    failover_reason="pre_first_token_retry",
                    t_start=t_start,
                )

        reason = (
            "spot_draining"
            if fsm.state == SpotState.DRAINING_2MIN
            else f"spot_{fsm.state.value.lower()}"
        )
        return await _prepare_overflow_stream(
            canonical,
            pool,
            failover_reason=reason,
            t_start=t_start,
        )

    async def _verify_internal_webhook(request: Request) -> bytes:
        body = await request.body()
        try:
            verifier.verify(
                payload_bytes=body,
                timestamp_header=request.headers.get("X-NKI-Timestamp"),
                signature_header=request.headers.get("X-NKI-Signature"),
            )
        except WebhookAuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        return body

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "spot_state": fsm.state.value,
            "in_flight_primary": telemetry.in_flight_primary,
            "in_flight_overflow": telemetry.in_flight_overflow,
            "flapping_tripped": flapping_breaker.is_tripped(),
        }

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        return {
            "status": "ready",
            "spot_state": fsm.state.value,
            "providers": cascade.states_snapshot(),
        }

    @app.post("/internal/spot/signal")
    async def handle_spot_signal(request: Request) -> dict[str, Any]:
        body = await _verify_internal_webhook(request)
        payload = json.loads(body.decode("utf-8"))
        signal_type = str(payload.get("signal_type", "spot_termination"))
        inst_id = str(payload.get("instance_id", fsm.instance_id or "unknown"))

        flapping_tripped = flapping_breaker.record_reclaim()
        transition = fsm.on_spot_signal(signal_type=signal_type, instance_id=inst_id)
        if telemetry.in_flight_primary == 0 and fsm.state == SpotState.DRAINING_2MIN:
            fsm.check_drain_completion(in_flight_requests=0)

        return {
            "accepted": True,
            "previous_state": transition.previous_state.value,
            "spot_state": fsm.state.value,
            "drain_seconds_remaining": fsm.drain_seconds_remaining(),
            "in_flight_primary": telemetry.in_flight_primary,
            "flapping_tripped": flapping_tripped,
            "can_launch_replacement": flapping_breaker.can_launch_replacement(),
        }

    @app.post("/internal/spot/heartbeat")
    async def handle_spot_heartbeat(request: Request) -> dict[str, Any]:
        body = await _verify_internal_webhook(request)
        payload = json.loads(body.decode("utf-8"))
        inst_id = str(payload.get("instance_id", fsm.instance_id or "unknown"))
        reported_in_flight = int(payload.get("in_flight_requests", telemetry.in_flight_primary))
        ready = bool(payload.get("ready", False))

        transition = fsm.record_heartbeat(
            instance_id=inst_id,
            in_flight_requests=max(reported_in_flight, telemetry.in_flight_primary),
            ready=ready,
        )
        return {
            "accepted": True,
            "previous_state": transition.previous_state.value,
            "spot_state": fsm.state.value,
            "reason": transition.reason,
        }

    @app.post("/internal/spot/lifecycle")
    async def handle_spot_lifecycle(request: Request) -> dict[str, Any]:
        body = await _verify_internal_webhook(request)
        payload = json.loads(body.decode("utf-8"))
        stage = str(payload.get("stage", "")).upper()
        inst_id = str(payload.get("instance_id", fsm.instance_id or "unknown"))

        if stage == "BOOTING_REPLACEMENT":
            if not flapping_breaker.can_launch_replacement():
                return {
                    "accepted": False,
                    "spot_state": fsm.state.value,
                    "reason": "flapping_circuit_breaker_tripped",
                }
            res = fsm.on_replacement_booting(inst_id)
            telemetry.hydration = HydrationProgress(active=False)
        elif stage == "HYDRATING_NEFF":
            res = fsm.on_replacement_hydrating(inst_id)
            telemetry.hydration = HydrationProgress(
                active=True,
                neff_pct=payload.get("neff_pct"),
                weights_pct=payload.get("weights_pct"),
                hydrated_gib=payload.get("hydrated_gib"),
                total_gib=payload.get("total_gib"),
                measured_mib_s=payload.get("measured_mib_s"),
            )
        elif stage == "READY":
            res = fsm.on_replacement_ready(inst_id)
            telemetry.hydration = HydrationProgress(active=False, neff_pct=100.0, weights_pct=100.0)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported lifecycle stage: {stage}")

        return {
            "accepted": True,
            "previous_state": res.previous_state.value,
            "spot_state": fsm.state.value,
            "reason": res.reason,
        }

    async def _serialize_openai_sse(
        prepared: PreparedStream,
        canonical: CanonicalInferenceRequest,
    ) -> AsyncIterator[str]:
        created = int(time.time())
        cid = f"chatcmpl-{canonical.request_id}"
        sent_role = False

        async for chunk in prepared.chunks:
            if isinstance(chunk, StreamStart) and not sent_role:
                sent_role = True
                yield _format_sse(
                    json.dumps(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": prepared.resolved_model,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        }
                    )
                )
            elif isinstance(chunk, ThinkingDelta):
                if not sent_role:
                    sent_role = True
                    yield _format_sse(
                        json.dumps(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": prepared.resolved_model,
                                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                            }
                        )
                    )
                yield _format_sse(
                    json.dumps(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": prepared.resolved_model,
                            "choices": [
                                {"index": 0, "delta": {"reasoning_content": chunk.thinking}, "finish_reason": None}
                            ],
                        }
                    )
                )
            elif isinstance(chunk, TextDelta):
                if not sent_role:
                    sent_role = True
                    yield _format_sse(
                        json.dumps(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": prepared.resolved_model,
                                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                            }
                        )
                    )
                yield _format_sse(
                    json.dumps(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": prepared.resolved_model,
                            "choices": [{"index": 0, "delta": {"content": chunk.text}, "finish_reason": None}],
                        }
                    )
                )
            elif isinstance(chunk, StreamEnd):
                yield _format_sse(
                    json.dumps(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": prepared.resolved_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                    )
                )
                if canonical.include_usage:
                    yield _format_sse(
                        json.dumps(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": prepared.resolved_model,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": chunk.usage.input_tokens,
                                    "completion_tokens": chunk.usage.output_tokens,
                                    "total_tokens": chunk.usage.input_tokens + chunk.usage.output_tokens,
                                },
                            }
                        )
                    )
        yield _format_sse("[DONE]")

    async def _serialize_anthropic_sse(
        prepared: PreparedStream,
        canonical: CanonicalInferenceRequest,
    ) -> AsyncIterator[str]:
        msg_id = f"msg_{canonical.request_id}"
        started = False
        thinking_buf: dict[int, list[str]] = {}
        signed_blocks: set[int] = set()

        async for chunk in prepared.chunks:
            if isinstance(chunk, StreamStart) and not started:
                started = True
                yield _format_sse(
                    json.dumps(
                        {
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": prepared.resolved_model,
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {"input_tokens": chunk.input_tokens, "output_tokens": 0},
                            },
                        }
                    ),
                    event="message_start",
                )
            elif isinstance(chunk, BlockStart):
                if not started:
                    started = True
                    yield _format_sse(
                        json.dumps(
                            {
                                "type": "message_start",
                                "message": {
                                    "id": msg_id,
                                    "type": "message",
                                    "role": "assistant",
                                    "model": prepared.resolved_model,
                                    "content": [],
                                    "stop_reason": None,
                                    "stop_sequence": None,
                                    "usage": {"input_tokens": 0, "output_tokens": 0},
                                },
                            }
                        ),
                        event="message_start",
                    )
                if chunk.block_type == "thinking":
                    thinking_buf[chunk.index] = []
                    cb: dict[str, Any] = {"type": "thinking", "thinking": ""}
                else:
                    cb = {"type": "text", "text": ""}
                yield _format_sse(
                    json.dumps({"type": "content_block_start", "index": chunk.index, "content_block": cb}),
                    event="content_block_start",
                )
            elif isinstance(chunk, ThinkingDelta):
                thinking_buf.setdefault(chunk.index, []).append(chunk.thinking)
                yield _format_sse(
                    json.dumps(
                        {
                            "type": "content_block_delta",
                            "index": chunk.index,
                            "delta": {"type": "thinking_delta", "thinking": chunk.thinking},
                        }
                    ),
                    event="content_block_delta",
                )
            elif isinstance(chunk, ThinkingSignature):
                signed_blocks.add(chunk.index)
                yield _format_sse(
                    json.dumps(
                        {
                            "type": "content_block_delta",
                            "index": chunk.index,
                            "delta": {"type": "signature_delta", "signature": chunk.signature},
                        }
                    ),
                    event="content_block_delta",
                )
            elif isinstance(chunk, TextDelta):
                yield _format_sse(
                    json.dumps(
                        {
                            "type": "content_block_delta",
                            "index": chunk.index,
                            "delta": {"type": "text_delta", "text": chunk.text},
                        }
                    ),
                    event="content_block_delta",
                )
            elif isinstance(chunk, BlockStop):
                if chunk.index in thinking_buf and chunk.index not in signed_blocks:
                    sig = _sign_thinking("".join(thinking_buf[chunk.index]), resolved_thinking_secret)
                    signed_blocks.add(chunk.index)
                    yield _format_sse(
                        json.dumps(
                            {
                                "type": "content_block_delta",
                                "index": chunk.index,
                                "delta": {"type": "signature_delta", "signature": sig},
                            }
                        ),
                        event="content_block_delta",
                    )
                yield _format_sse(
                    json.dumps({"type": "content_block_stop", "index": chunk.index}),
                    event="content_block_stop",
                )
            elif isinstance(chunk, StreamEnd):
                yield _format_sse(
                    json.dumps(
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                            "usage": {"output_tokens": chunk.usage.output_tokens},
                        }
                    ),
                    event="message_delta",
                )
                yield _format_sse(json.dumps({"type": "message_stop"}), event="message_stop")

    @app.post("/v1/chat/completions")
    async def cp_openai_chat(request: Request) -> Response:
        payload = await request.json()
        request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
        try:
            canonical = _parse_openai_payload(payload, request_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        prepared = await _route_and_prepare(canonical)
        if canonical.stream:
            return StreamingResponse(
                _serialize_openai_sse(prepared, canonical),
                media_type="text/event-stream",
                headers=prepared.headers,
            )

        texts: list[str] = []
        input_tokens = 0
        output_tokens = 0
        async for chunk in prepared.chunks:
            if isinstance(chunk, StreamStart):
                input_tokens = chunk.input_tokens
            elif isinstance(chunk, TextDelta):
                texts.append(chunk.text)
            elif isinstance(chunk, StreamEnd):
                input_tokens = chunk.usage.input_tokens
                output_tokens = chunk.usage.output_tokens

        return JSONResponse(
            content={
                "id": f"chatcmpl-{request_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": prepared.resolved_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(texts)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                },
            },
            headers=prepared.headers,
        )

    @app.post("/v1/messages")
    async def cp_anthropic_messages(request: Request) -> Response:
        payload = await request.json()
        request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
        try:
            canonical = _parse_anthropic_payload(payload, request_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        prepared = await _route_and_prepare(canonical)
        if canonical.stream:
            return StreamingResponse(
                _serialize_anthropic_sse(prepared, canonical),
                media_type="text/event-stream",
                headers=prepared.headers,
            )

        texts: list[str] = []
        thinkings: list[str] = []
        input_tokens = 0
        output_tokens = 0
        async for chunk in prepared.chunks:
            if isinstance(chunk, StreamStart):
                input_tokens = chunk.input_tokens
            elif isinstance(chunk, ThinkingDelta):
                thinkings.append(chunk.thinking)
            elif isinstance(chunk, TextDelta):
                texts.append(chunk.text)
            elif isinstance(chunk, StreamEnd):
                input_tokens = chunk.usage.input_tokens
                output_tokens = chunk.usage.output_tokens

        content_blocks: list[dict[str, Any]] = []
        if thinkings:
            full_t = "".join(thinkings)
            content_blocks.append(
                {
                    "type": "thinking",
                    "thinking": full_t,
                    "signature": _sign_thinking(full_t, resolved_thinking_secret),
                }
            )
        content_blocks.append({"type": "text", "text": "".join(texts)})
        return JSONResponse(
            content={
                "id": f"msg_{request_id}",
                "type": "message",
                "role": "assistant",
                "model": prepared.resolved_model,
                "content": content_blocks,
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
            },
            headers=prepared.headers,
        )

    @app.post("/v1/messages/count_tokens")
    async def cp_anthropic_count_tokens(request: Request) -> dict[str, int]:
        payload = await request.json()
        raw_len = len(json.dumps(payload, ensure_ascii=False))
        return {"input_tokens": max(1, math.ceil(raw_len / 4))}

    return app


def create_app_from_env() -> FastAPI:
    """ASGI factory entrypoint for ECS Fargate / container deployments."""
    stack_path = Path(
        os.environ.get("NKI_BOX_STACK_CONFIG", "/app/configs/stacks/canonical_10_4_2.yaml")
    )
    raw = yaml.safe_load(stack_path.read_text(encoding="utf-8"))
    stack = StackConfig.model_validate(raw)

    primary_url = os.environ.get("NKI_BOX_PRIMARY_GATEWAY_URL", "").strip()
    primary_client: PrimaryBackendClient | None = (
        HTTPPrimaryBackendClient(base_url=primary_url) if primary_url else None
    )
    initial_state_raw = os.environ.get("NKI_BOX_INITIAL_SPOT_STATE", "WARM_SPOT").upper()
    initial_state = SpotState(initial_state_raw)
    return create_control_plane_app(
        stack,
        primary_client=primary_client,
        initial_spot_state=initial_state,
    )

