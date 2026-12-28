# SPDX-License-Identifier: Apache-2.0
"""Canonical IR Overflow Adapters for AWS Bedrock, OpenRouter, and Gate 1/3 Deterministic Chaos."""

from __future__ import annotations

import asyncio
import importlib
import json
import math
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from nki_box.contracts.ir import (
    BlockStart,
    BlockStop,
    CanonicalInferenceRequest,
    CanonicalStreamChunk,
    StreamEnd,
    StreamStart,
    TextDelta,
    TextPart,
    ThinkingDelta,
    ThinkingPart,
    TokenUsage,
    ToolCallPart,
    ToolResultPart,
)


class OverflowProviderError(RuntimeError):
    """Raised when an external Overflow provider fails before or during generation."""

    def __init__(self, provider: str, message: str, *, retryable: bool = True) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.retryable = retryable


class OverflowAdapter(Protocol):
    """Protocol implemented by every external Overflow provider adapter."""

    provider_name: str

    def stream(
        self,
        request: CanonicalInferenceRequest,
        model_id: str,
    ) -> AsyncIterator[CanonicalStreamChunk]: ...


def _extract_plain_text(request: CanonicalInferenceRequest) -> str:
    parts: list[str] = list(request.system_blocks)
    for msg in request.messages:
        for p in msg.parts:
            if isinstance(p, TextPart):
                parts.append(p.text)
            elif isinstance(p, ThinkingPart):
                parts.append(p.thinking)
            elif isinstance(p, ToolCallPart):
                parts.append(p.arguments_json)
            elif isinstance(p, ToolResultPart):
                parts.append(p.content)
    return "\n".join(parts)


def _to_bedrock_converse_payload(
    request: CanonicalInferenceRequest,
    model_id: str,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    for msg in request.messages:
        role = "assistant" if msg.role == "assistant" else "user"
        content_blocks: list[dict[str, Any]] = []
        for part in msg.parts:
            if isinstance(part, TextPart):
                content_blocks.append({"text": part.text})
            elif isinstance(part, ToolResultPart):
                content_blocks.append(
                    {
                        "toolResult": {
                            "toolUseId": part.tool_use_id,
                            "content": [{"text": part.content}],
                            "status": "error" if part.is_error else "success",
                        }
                    }
                )
            elif isinstance(part, ToolCallPart):
                try:
                    parsed_input = json.loads(part.arguments_json)
                except json.JSONDecodeError:
                    parsed_input = {"raw": part.arguments_json}
                content_blocks.append(
                    {
                        "toolUse": {
                            "toolUseId": part.id,
                            "name": part.name,
                            "input": parsed_input,
                        }
                    }
                )
        if content_blocks:
            messages.append({"role": role, "content": content_blocks})

    payload: dict[str, Any] = {
        "modelId": model_id,
        "messages": messages,
        "inferenceConfig": {
            "maxTokens": request.sampling.max_tokens,
            "temperature": request.sampling.temperature,
            "topP": request.sampling.top_p,
        },
    }
    if request.system_blocks:
        payload["system"] = [{"text": blk} for blk in request.system_blocks]
    if request.sampling.stop_sequences:
        payload["inferenceConfig"]["stopSequences"] = list(request.sampling.stop_sequences)
    return payload


def _to_openrouter_payload(
    request: CanonicalInferenceRequest,
    model_id: str,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": blk} for blk in request.system_blocks
    ]
    for msg in request.messages:
        text_chunks = [p.text for p in msg.parts if isinstance(p, TextPart)]
        content = "\n".join(text_chunks)
        messages.append({"role": "user" if msg.role == "tool" else msg.role, "content": content})

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": request.sampling.temperature,
        "top_p": request.sampling.top_p,
        "max_tokens": request.sampling.max_tokens,
        "stream": True,
    }
    if request.sampling.stop_sequences:
        payload["stop"] = list(request.sampling.stop_sequences)
    return payload


class BedrockOverflowAdapter:
    """AWS Bedrock ConverseStream adapter (lazy boto3 import, zero raw credentials)."""

    provider_name = "bedrock"

    def __init__(
        self,
        *,
        region: str = "us-east-2",
        bedrock_client: Any | None = None,
    ) -> None:
        self.region = region
        self._bedrock_client = bedrock_client

    def _get_client(self) -> Any:
        if self._bedrock_client is not None:
            return self._bedrock_client
        try:
            boto3 = importlib.import_module("boto3")
        except ImportError as exc:
            raise OverflowProviderError(
                self.provider_name,
                "boto3 is not installed; cannot invoke AWS Bedrock",
            ) from exc
        self._bedrock_client = boto3.client("bedrock-runtime", region_name=self.region)
        return self._bedrock_client

    async def stream(
        self,
        request: CanonicalInferenceRequest,
        model_id: str,
    ) -> AsyncIterator[CanonicalStreamChunk]:
        payload = _to_bedrock_converse_payload(request, model_id)
        try:
            client = self._get_client()
            response = await asyncio.to_thread(client.converse_stream, **payload)
        except OverflowProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise OverflowProviderError(self.provider_name, str(exc)) from exc

        input_tokens = max(1, math.ceil(len(_extract_plain_text(request)) / 4))
        output_tokens = 0
        yield StreamStart(
            request_id=request.request_id,
            model_alias=model_id,
            backend="overflow-bedrock",
            pool_id=None,
            kernel_engine="overflow-api",
            transport="none",
            input_tokens=input_tokens,
        )
        yield BlockStart(index=0, block_type="text")

        event_stream = response.get("stream", [])
        for event in event_stream:
            if not isinstance(event, dict):
                continue
            delta_block = event.get("contentBlockDelta")
            if isinstance(delta_block, dict):
                delta = delta_block.get("delta") or {}
                text = delta.get("text")
                if isinstance(text, str) and text:
                    output_tokens += max(1, len(text.split()))
                    yield TextDelta(index=0, text=text)
            metadata = event.get("metadata")
            if isinstance(metadata, dict):
                usage = metadata.get("usage") or {}
                if usage.get("inputTokens") is not None:
                    input_tokens = int(usage["inputTokens"])
                if usage.get("outputTokens") is not None:
                    output_tokens = int(usage["outputTokens"])

        yield BlockStop(index=0)
        yield StreamEnd(
            stop_reason="end_turn",
            usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        )


class OpenRouterOverflowAdapter:
    """OpenRouter streaming SSE adapter reading credentials strictly from ``api_key_env``."""

    provider_name = "openrouter"

    def __init__(
        self,
        *,
        api_key_env: str = "OPENROUTER_API_KEY",
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_sec: float = 45.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self._http_client = http_client

    async def stream(
        self,
        request: CanonicalInferenceRequest,
        model_id: str,
    ) -> AsyncIterator[CanonicalStreamChunk]:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key and self._http_client is None:
            raise OverflowProviderError(
                self.provider_name,
                f"Environment variable {self.api_key_env} is not set",
            )

        payload = _to_openrouter_payload(request, model_id)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "NKI-Magic-Box-Overflow",
        }
        url = f"{self.base_url}/chat/completions"

        input_tokens = max(1, math.ceil(len(_extract_plain_text(request)) / 4))
        output_tokens = 0

        client = self._http_client or httpx.AsyncClient(timeout=self.timeout_sec)
        close_after = self._http_client is None
        try:
            async with client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code >= 400:
                    err_body = (await resp.aread()).decode("utf-8", errors="ignore")
                    raise OverflowProviderError(
                        self.provider_name,
                        f"HTTP {resp.status_code}: {err_body[:200]}",
                    )

                yield StreamStart(
                    request_id=request.request_id,
                    model_alias=model_id,
                    backend="overflow-openrouter",
                    pool_id=None,
                    kernel_engine="overflow-api",
                    transport="none",
                    input_tokens=input_tokens,
                )
                yield BlockStart(index=0, block_type="text")

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw_data = line[len("data:") :].strip()
                    if not raw_data or raw_data == "[DONE]":
                        continue
                    try:
                        parsed = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue
                    choices = parsed.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            output_tokens += max(1, len(content.split()))
                            yield TextDelta(index=0, text=content)
                    usage = parsed.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            input_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            output_tokens = int(usage["completion_tokens"])

                yield BlockStop(index=0)
                yield StreamEnd(
                    stop_reason="end_turn",
                    usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
                )
        except OverflowProviderError:
            raise
        except httpx.HTTPError as exc:
            raise OverflowProviderError(self.provider_name, str(exc)) from exc
        finally:
            if close_after:
                await client.aclose()


@dataclass
class RecordedOverflowCall:
    provider: str
    request_id: str
    model_id: str
    received_text: str


@dataclass
class DeterministicOverflowAdapter:
    """Gate 1 & Gate 3 deterministic Overflow adapter that records every egress payload for PII audit."""

    provider_name: str
    should_fail: bool = False
    fail_message: str = "simulated_provider_outage"
    token_delay_sec: float = 0.0
    echo_prompt: bool = True
    calls: list[RecordedOverflowCall] = field(default_factory=list)

    async def stream(
        self,
        request: CanonicalInferenceRequest,
        model_id: str,
    ) -> AsyncIterator[CanonicalStreamChunk]:
        received_text = _extract_plain_text(request)
        self.calls.append(
            RecordedOverflowCall(
                provider=self.provider_name,
                request_id=request.request_id,
                model_id=model_id,
                received_text=received_text,
            )
        )
        if self.should_fail:
            raise OverflowProviderError(self.provider_name, self.fail_message)

        input_tokens = max(1, math.ceil(len(received_text) / 4))
        yield StreamStart(
            request_id=request.request_id,
            model_alias=model_id,
            backend=f"overflow-{self.provider_name}",
            pool_id=None,
            kernel_engine="overflow-api",
            transport="none",
            input_tokens=input_tokens,
        )

        block_idx = 0
        output_tokens = 0
        if request.thinking.enabled:
            yield BlockStart(index=block_idx, block_type="thinking")
            thought = f"Overflow ({self.provider_name}) reasoning step."
            output_tokens += len(thought.split())
            yield ThinkingDelta(index=block_idx, thinking=thought)
            yield BlockStop(index=block_idx)
            block_idx += 1

        yield BlockStart(index=block_idx, block_type="text")
        if self.echo_prompt:
            reply = f"[overflow:{self.provider_name}:{model_id}] Processed: {received_text[:200]}"
        else:
            reply = f"[overflow:{self.provider_name}:{model_id}] Response ready."

        # Deliberately emit in small 7-char chunks to stress-test StreamingPIIUnmasker across chunk boundaries!
        chunk_size = 7
        for pos in range(0, len(reply), chunk_size):
            if self.token_delay_sec > 0.0:
                await asyncio.sleep(self.token_delay_sec)
            piece = reply[pos : pos + chunk_size]
            output_tokens += 1
            yield TextDelta(index=block_idx, text=piece)

        yield BlockStop(index=block_idx)
        yield StreamEnd(
            stop_reason="end_turn",
            usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        )
