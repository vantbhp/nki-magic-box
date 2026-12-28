# SPDX-License-Identifier: Apache-2.0
"""OpenAI API adapter (/v1/chat/completions, /v1/completions, /v1/embeddings) <-> Canonical IR."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from nki_box.contracts.ir import (
    BlockStart,
    BlockStop,
    CanonicalInferenceRequest,
    CanonicalMessage,
    CanonicalStreamChunk,
    CanonicalToolDef,
    ContentPart,
    SamplingParams,
    StreamEnd,
    StreamError,
    StreamStart,
    TextDelta,
    TextPart,
    ThinkingConfig,
    ThinkingDelta,
    ThinkingPart,
    ToolCallPart,
    ToolInputDelta,
    ToolResultPart,
)
from nki_box.gateway.sse import OPENAI_KEEPALIVE_FRAME, format_sse_event, with_sse_keepalive


@dataclass(frozen=True)
class EmbeddingsRequest:
    model: str
    inputs: list[str]


def _extract_text_from_openai_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    pieces.append(item["text"])
                elif isinstance(item.get("content"), str):
                    pieces.append(item["content"])
        return "\n".join(pieces)
    return str(content)


def _normalize_stop(raw_stop: Any) -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop]
    if isinstance(raw_stop, list):
        return [str(s) for s in raw_stop]
    return []


def _normalize_tool_choice(raw: Any) -> str:
    if raw is None:
        return "auto"
    if isinstance(raw, str):
        if raw in ("auto", "none", "any"):
            return raw
        if raw == "required":
            return "any"
        return raw
    if isinstance(raw, dict):
        fn = raw.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return str(fn["name"])
    return "auto"


def parse_openai_chat_request(
    payload: dict[str, Any],
    request_id: str,
) -> CanonicalInferenceRequest:
    """Translate an OpenAI /v1/chat/completions payload into CanonicalInferenceRequest."""
    model = str(payload.get("model", "auto"))
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("OpenAI chat request requires a non-empty 'messages' list")

    system_blocks: list[str] = []
    messages: list[CanonicalMessage] = []

    for msg in raw_messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be a JSON object")
        role = str(msg.get("role", "user"))
        if role in ("system", "developer"):
            text = _extract_text_from_openai_content(msg.get("content"))
            if text:
                system_blocks.append(text)
            continue

        if role == "tool":
            tool_call_id = str(msg.get("tool_call_id", "call_unknown"))
            text = _extract_text_from_openai_content(msg.get("content"))
            messages.append(
                CanonicalMessage(
                    role="tool",
                    parts=[ToolResultPart(tool_use_id=tool_call_id, content=text)],
                )
            )
            continue

        parts: list[ContentPart] = []
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            parts.append(ThinkingPart(thinking=reasoning))

        text_content = _extract_text_from_openai_content(msg.get("content"))
        if text_content:
            parts.append(TextPart(text=text_content))

        raw_tool_calls = msg.get("tool_calls")
        if isinstance(raw_tool_calls, list):
            for tc in raw_tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                call_id = str(tc.get("id", "call_0"))
                name = str(fn.get("name", ""))
                args = fn.get("arguments", "{}")
                args_json = args if isinstance(args, str) else json.dumps(args)
                parts.append(ToolCallPart(id=call_id, name=name, arguments_json=args_json))

        if not parts:
            parts.append(TextPart(text=""))

        canonical_role: Literal["user", "assistant"] = (
            "assistant" if role == "assistant" else "user"
        )
        messages.append(CanonicalMessage(role=canonical_role, parts=parts))

    tools: list[CanonicalToolDef] = []
    raw_tools = payload.get("tools")
    if isinstance(raw_tools, list):
        for tool in raw_tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if tool.get("type") == "function" else tool
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                schema = fn.get("parameters") or fn.get("input_schema") or {}
                tools.append(
                    CanonicalToolDef(
                        name=fn["name"],
                        description=str(fn.get("description", "")),
                        input_schema=schema if isinstance(schema, dict) else {},
                    )
                )

    max_tokens_raw = payload.get("max_completion_tokens")
    if max_tokens_raw is None:
        max_tokens_raw = payload.get("max_tokens", 1024)

    sampling = SamplingParams(
        temperature=float(payload.get("temperature", 0.7)),
        top_p=float(payload.get("top_p", 1.0)),
        max_tokens=max(1, int(max_tokens_raw)),
        stop_sequences=_normalize_stop(payload.get("stop")),
        seed=int(payload["seed"]) if payload.get("seed") is not None else None,
    )

    thinking_enabled = False
    budget_tokens: int | None = None
    raw_thinking = payload.get("thinking")
    if isinstance(raw_thinking, dict) and raw_thinking.get("type") == "enabled":
        thinking_enabled = True
        if raw_thinking.get("budget_tokens") is not None:
            budget_tokens = int(raw_thinking["budget_tokens"])
    elif payload.get("reasoning_effort") in ("low", "medium", "high"):
        thinking_enabled = True
        effort_map = {"low": 256, "medium": 1024, "high": 4096}
        budget_tokens = effort_map[str(payload["reasoning_effort"])]

    stream_options = payload.get("stream_options")
    include_usage = True
    if isinstance(stream_options, dict) and "include_usage" in stream_options:
        include_usage = bool(stream_options["include_usage"])

    return CanonicalInferenceRequest(
        request_id=request_id,
        source_protocol="openai_chat",
        model_alias=model,
        system_blocks=system_blocks,
        messages=messages,
        tools=tools,
        tool_choice=_normalize_tool_choice(payload.get("tool_choice")),
        sampling=sampling,
        thinking=ThinkingConfig(enabled=thinking_enabled, budget_tokens=budget_tokens),
        stream=bool(payload.get("stream", False)),
        include_usage=include_usage,
    )


def parse_openai_completion_request(
    payload: dict[str, Any],
    request_id: str,
) -> CanonicalInferenceRequest:
    """Translate an OpenAI /v1/completions payload into CanonicalInferenceRequest."""
    model = str(payload.get("model", "auto"))
    prompt_raw = payload.get("prompt", "")
    if isinstance(prompt_raw, list):
        prompt = "\n".join(str(p) for p in prompt_raw)
    else:
        prompt = str(prompt_raw)

    sampling = SamplingParams(
        temperature=float(payload.get("temperature", 0.7)),
        top_p=float(payload.get("top_p", 1.0)),
        max_tokens=max(1, int(payload.get("max_tokens", 256))),
        stop_sequences=_normalize_stop(payload.get("stop")),
        seed=int(payload["seed"]) if payload.get("seed") is not None else None,
    )
    stream_options = payload.get("stream_options")
    include_usage = True
    if isinstance(stream_options, dict) and "include_usage" in stream_options:
        include_usage = bool(stream_options["include_usage"])

    return CanonicalInferenceRequest(
        request_id=request_id,
        source_protocol="openai_completion",
        model_alias=model,
        system_blocks=[],
        messages=[CanonicalMessage(role="user", parts=[TextPart(text=prompt)])],
        sampling=sampling,
        stream=bool(payload.get("stream", False)),
        include_usage=include_usage,
    )


def parse_openai_embeddings_request(payload: dict[str, Any]) -> EmbeddingsRequest:
    """Parse an OpenAI /v1/embeddings payload."""
    model = str(payload.get("model", "auto"))
    raw_input = payload.get("input")
    if isinstance(raw_input, str):
        inputs = [raw_input]
    elif isinstance(raw_input, list) and all(isinstance(x, str) for x in raw_input):
        inputs = list(raw_input)
    else:
        raise ValueError("OpenAI embeddings 'input' must be a string or list of strings")
    if not inputs:
        raise ValueError("OpenAI embeddings 'input' must not be empty")
    return EmbeddingsRequest(model=model, inputs=inputs)


def _map_openai_finish_reason(stop_reason: str) -> str:
    mapping = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_use": "tool_calls",
        "aborted_spot_reclaim": "stop",
    }
    return mapping.get(stop_reason, "stop")


def chunks_to_openai_chat_response(
    chunks: list[CanonicalStreamChunk],
    request: CanonicalInferenceRequest,
    *,
    resolved_model: str | None = None,
) -> dict[str, Any]:
    """Assemble CanonicalStreamChunk sequence into a non-streaming OpenAI ChatCompletion JSON."""
    created = int(time.time())
    model_name = resolved_model or request.model_alias
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    finish_reason = "stop"
    input_tokens = 0
    output_tokens = 0

    for chunk in chunks:
        if isinstance(chunk, StreamStart):
            input_tokens = chunk.input_tokens
        elif isinstance(chunk, BlockStart) and chunk.block_type == "tool_use":
            tool_calls_by_index[chunk.index] = {
                "id": chunk.tool_id or f"call_{chunk.index}",
                "type": "function",
                "function": {"name": chunk.tool_name or "", "arguments": ""},
            }
        elif isinstance(chunk, TextDelta):
            text_parts.append(chunk.text)
        elif isinstance(chunk, ThinkingDelta):
            thinking_parts.append(chunk.thinking)
        elif isinstance(chunk, ToolInputDelta):
            if chunk.index in tool_calls_by_index:
                tool_calls_by_index[chunk.index]["function"]["arguments"] += chunk.partial_json
        elif isinstance(chunk, StreamEnd):
            finish_reason = _map_openai_finish_reason(chunk.stop_reason)
            input_tokens = chunk.usage.input_tokens
            output_tokens = chunk.usage.output_tokens

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) if text_parts else (None if tool_calls_by_index else ""),
    }
    if thinking_parts:
        message["reasoning_content"] = "".join(thinking_parts)
    if tool_calls_by_index:
        message["tool_calls"] = [tool_calls_by_index[idx] for idx in sorted(tool_calls_by_index)]

    return {
        "id": f"chatcmpl-{request.request_id}",
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


def chunks_to_openai_completion_response(
    chunks: list[CanonicalStreamChunk],
    request: CanonicalInferenceRequest,
    *,
    resolved_model: str | None = None,
) -> dict[str, Any]:
    """Assemble CanonicalStreamChunk sequence into a non-streaming OpenAI Completion JSON."""
    created = int(time.time())
    model_name = resolved_model or request.model_alias
    text_parts: list[str] = []
    finish_reason = "stop"
    input_tokens = 0
    output_tokens = 0

    for chunk in chunks:
        if isinstance(chunk, StreamStart):
            input_tokens = chunk.input_tokens
        elif isinstance(chunk, TextDelta):
            text_parts.append(chunk.text)
        elif isinstance(chunk, StreamEnd):
            finish_reason = _map_openai_finish_reason(chunk.stop_reason)
            input_tokens = chunk.usage.input_tokens
            output_tokens = chunk.usage.output_tokens

    return {
        "id": f"cmpl-{request.request_id}",
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "text": "".join(text_parts),
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


def build_openai_embeddings_response(
    *,
    model: str,
    embeddings: list[list[float]],
    prompt_tokens: int,
) -> dict[str, Any]:
    """Format embeddings vectors into standard OpenAI /v1/embeddings response."""
    return {
        "object": "list",
        "model": model,
        "data": [
            {
                "object": "embedding",
                "index": idx,
                "embedding": vec,
            }
            for idx, vec in enumerate(embeddings)
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens,
        },
    }


async def _raw_openai_chat_sse(
    chunks: AsyncIterator[CanonicalStreamChunk],
    request: CanonicalInferenceRequest,
    resolved_model: str,
) -> AsyncIterator[str]:
    created = int(time.time())
    completion_id = f"chatcmpl-{request.request_id}"
    sent_role = False
    tool_slot_by_block: dict[int, int] = {}
    next_tool_slot = 0

    def _chunk_payload(
        delta: dict[str, Any],
        finish_reason: str | None = None,
        usage: dict[str, int] | None = None,
    ) -> str:
        obj: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": resolved_model,
            "choices": [] if usage is not None and not delta and finish_reason is None else [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }
        if usage is not None:
            obj["usage"] = usage
        return format_sse_event(json.dumps(obj, ensure_ascii=False))

    async for chunk in chunks:
        if isinstance(chunk, StreamStart):
            if not sent_role:
                sent_role = True
                yield _chunk_payload({"role": "assistant"})
        elif isinstance(chunk, BlockStart):
            if not sent_role:
                sent_role = True
                yield _chunk_payload({"role": "assistant"})
            if chunk.block_type == "tool_use":
                slot = next_tool_slot
                next_tool_slot += 1
                tool_slot_by_block[chunk.index] = slot
                yield _chunk_payload(
                    {
                        "tool_calls": [
                            {
                                "index": slot,
                                "id": chunk.tool_id or f"call_{slot}",
                                "type": "function",
                                "function": {"name": chunk.tool_name or "", "arguments": ""},
                            }
                        ]
                    }
                )
        elif isinstance(chunk, ThinkingDelta):
            if not sent_role:
                sent_role = True
                yield _chunk_payload({"role": "assistant"})
            yield _chunk_payload({"reasoning_content": chunk.thinking})
        elif isinstance(chunk, TextDelta):
            if not sent_role:
                sent_role = True
                yield _chunk_payload({"role": "assistant"})
            yield _chunk_payload({"content": chunk.text})
        elif isinstance(chunk, ToolInputDelta):
            slot = tool_slot_by_block.get(chunk.index, 0)
            yield _chunk_payload(
                {
                    "tool_calls": [
                        {
                            "index": slot,
                            "function": {"arguments": chunk.partial_json},
                        }
                    ]
                }
            )
        elif isinstance(chunk, BlockStop):
            continue
        elif isinstance(chunk, StreamEnd):
            finish_reason = _map_openai_finish_reason(chunk.stop_reason)
            yield _chunk_payload({}, finish_reason=finish_reason)
            if request.include_usage:
                yield _chunk_payload(
                    {},
                    finish_reason=None,
                    usage={
                        "prompt_tokens": chunk.usage.input_tokens,
                        "completion_tokens": chunk.usage.output_tokens,
                        "total_tokens": chunk.usage.input_tokens + chunk.usage.output_tokens,
                    },
                )
        elif isinstance(chunk, StreamError):
            err_payload = {
                "error": {
                    "type": chunk.error_type,
                    "message": chunk.message,
                }
            }
            yield format_sse_event(json.dumps(err_payload, ensure_ascii=False))

    yield format_sse_event("[DONE]")


def stream_openai_chat_sse(
    chunks: AsyncIterator[CanonicalStreamChunk],
    request: CanonicalInferenceRequest,
    *,
    resolved_model: str | None = None,
    keepalive_interval_sec: float = 15.0,
) -> AsyncIterator[str]:
    """Stream OpenAI /v1/chat/completions SSE chunks with keepalive and terminal [DONE]."""
    raw = _raw_openai_chat_sse(chunks, request, resolved_model or request.model_alias)
    return with_sse_keepalive(
        raw,
        keepalive_interval_sec=keepalive_interval_sec,
        keepalive_frame=OPENAI_KEEPALIVE_FRAME,
    )


async def _raw_openai_completion_sse(
    chunks: AsyncIterator[CanonicalStreamChunk],
    request: CanonicalInferenceRequest,
    resolved_model: str,
) -> AsyncIterator[str]:
    created = int(time.time())
    cmpl_id = f"cmpl-{request.request_id}"

    async for chunk in chunks:
        if isinstance(chunk, TextDelta):
            obj = {
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": resolved_model,
                "choices": [{"index": 0, "text": chunk.text, "finish_reason": None}],
            }
            yield format_sse_event(json.dumps(obj, ensure_ascii=False))
        elif isinstance(chunk, StreamEnd):
            obj = {
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": resolved_model,
                "choices": [
                    {
                        "index": 0,
                        "text": "",
                        "finish_reason": _map_openai_finish_reason(chunk.stop_reason),
                    }
                ],
            }
            if request.include_usage:
                obj["usage"] = {
                    "prompt_tokens": chunk.usage.input_tokens,
                    "completion_tokens": chunk.usage.output_tokens,
                    "total_tokens": chunk.usage.input_tokens + chunk.usage.output_tokens,
                }
            yield format_sse_event(json.dumps(obj, ensure_ascii=False))

    yield format_sse_event("[DONE]")


def stream_openai_completion_sse(
    chunks: AsyncIterator[CanonicalStreamChunk],
    request: CanonicalInferenceRequest,
    *,
    resolved_model: str | None = None,
    keepalive_interval_sec: float = 15.0,
) -> AsyncIterator[str]:
    """Stream OpenAI /v1/completions SSE chunks with keepalive and terminal [DONE]."""
    raw = _raw_openai_completion_sse(chunks, request, resolved_model or request.model_alias)
    return with_sse_keepalive(
        raw,
        keepalive_interval_sec=keepalive_interval_sec,
        keepalive_frame=OPENAI_KEEPALIVE_FRAME,
    )
