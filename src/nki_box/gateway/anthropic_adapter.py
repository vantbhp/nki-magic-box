# SPDX-License-Identifier: Apache-2.0
"""Anthropic API adapter (/v1/messages & /v1/messages/count_tokens) <-> Canonical IR."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import AsyncIterator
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
    ThinkingSignature,
    ToolCallPart,
    ToolInputDelta,
    ToolResultPart,
)
from nki_box.gateway.sse import ANTHROPIC_PING_FRAME, format_sse_event, with_sse_keepalive


def sign_thinking_block(thinking_text: str, secret: str) -> str:
    """Generate local HMAC-SHA256 signature for Anthropic Extended Thinking round-trip integrity."""
    digest = hmac.new(
        secret.encode("utf-8"),
        thinking_text.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"nkibox-sig-v1:{digest}"


def verify_thinking_signature(thinking_text: str, signature: str, secret: str) -> bool:
    """Constant-time verification of a local Extended Thinking HMAC-SHA256 signature."""
    expected = sign_thinking_block(thinking_text, secret)
    return hmac.compare_digest(expected, signature)


def _extract_system_blocks(raw_system: Any) -> list[str]:
    if raw_system is None:
        return []
    if isinstance(raw_system, str):
        return [raw_system] if raw_system else []
    if isinstance(raw_system, list):
        blocks: list[str] = []
        for item in raw_system:
            if isinstance(item, str) and item:
                blocks.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = str(item.get("text", ""))
                if text:
                    blocks.append(text)
        return blocks
    return [str(raw_system)]


def _normalize_anthropic_tool_choice(raw: Any) -> str:
    if raw is None:
        return "auto"
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        choice_type = raw.get("type")
        if choice_type in ("auto", "any", "none"):
            return str(choice_type)
        if choice_type == "tool" and isinstance(raw.get("name"), str):
            return str(raw["name"])
    return "auto"


def parse_anthropic_messages_request(
    payload: dict[str, Any],
    request_id: str,
    *,
    thinking_secret: str | None = None,
    require_valid_thinking_signature: bool = False,
) -> CanonicalInferenceRequest:
    """Translate an Anthropic /v1/messages request into CanonicalInferenceRequest."""
    model = str(payload.get("model", "auto"))
    system_blocks = _extract_system_blocks(payload.get("system"))

    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("Anthropic messages request requires a non-empty 'messages' list")

    messages: list[CanonicalMessage] = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            raise ValueError("Each Anthropic message must be a JSON object")
        role_raw = str(msg.get("role", "user"))
        role: Literal["user", "assistant"] = "assistant" if role_raw == "assistant" else "user"
        raw_content = msg.get("content", "")
        parts: list[ContentPart] = []

        if isinstance(raw_content, str):
            parts.append(TextPart(text=raw_content))
        elif isinstance(raw_content, list):
            for block in raw_content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    parts.append(TextPart(text=str(block.get("text", ""))))
                elif btype == "thinking":
                    thinking_text = str(block.get("thinking", ""))
                    sig = str(block.get("signature", ""))
                    if (
                        require_valid_thinking_signature
                        and thinking_secret is not None
                        and not verify_thinking_signature(thinking_text, sig, thinking_secret)
                    ):
                        raise ValueError("Invalid Extended Thinking HMAC-SHA256 signature")
                    parts.append(ThinkingPart(thinking=thinking_text, signature=sig))
                elif btype == "tool_use":
                    tool_input = block.get("input", {})
                    args_json = (
                        tool_input if isinstance(tool_input, str) else json.dumps(tool_input)
                    )
                    parts.append(
                        ToolCallPart(
                            id=str(block.get("id", "toolu_0")),
                            name=str(block.get("name", "")),
                            arguments_json=args_json,
                        )
                    )
                elif btype == "tool_result":
                    raw_res = block.get("content", "")
                    if isinstance(raw_res, list):
                        res_text = "\n".join(
                            str(item.get("text", ""))
                            for item in raw_res
                            if isinstance(item, dict)
                        )
                    else:
                        res_text = str(raw_res)
                    parts.append(
                        ToolResultPart(
                            tool_use_id=str(block.get("tool_use_id", "toolu_0")),
                            content=res_text,
                            is_error=bool(block.get("is_error", False)),
                        )
                    )

        if not parts:
            parts.append(TextPart(text=""))

        canonical_role: Literal["user", "assistant", "tool"] = (
            "tool"
            if role == "user" and all(isinstance(p, ToolResultPart) for p in parts)
            else role
        )
        messages.append(CanonicalMessage(role=canonical_role, parts=parts))

    tools: list[CanonicalToolDef] = []
    raw_tools = payload.get("tools")
    if isinstance(raw_tools, list):
        for tool in raw_tools:
            if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
                continue
            schema = tool.get("input_schema") or {}
            tools.append(
                CanonicalToolDef(
                    name=tool["name"],
                    description=str(tool.get("description", "")),
                    input_schema=schema if isinstance(schema, dict) else {},
                )
            )

    thinking_cfg = ThinkingConfig(enabled=False, budget_tokens=None)
    raw_thinking = payload.get("thinking")
    if isinstance(raw_thinking, dict) and raw_thinking.get("type") == "enabled":
        budget = raw_thinking.get("budget_tokens")
        thinking_cfg = ThinkingConfig(
            enabled=True,
            budget_tokens=int(budget) if budget is not None else 1024,
        )

    stop_sequences_raw = payload.get("stop_sequences")
    stop_sequences = (
        [str(s) for s in stop_sequences_raw] if isinstance(stop_sequences_raw, list) else []
    )

    sampling = SamplingParams(
        temperature=float(payload.get("temperature", 1.0 if thinking_cfg.enabled else 0.7)),
        top_p=float(payload.get("top_p", 1.0)),
        top_k=int(payload["top_k"]) if payload.get("top_k") is not None else None,
        max_tokens=max(1, int(payload.get("max_tokens", 1024))),
        stop_sequences=stop_sequences,
    )

    return CanonicalInferenceRequest(
        request_id=request_id,
        source_protocol="anthropic_messages",
        model_alias=model,
        system_blocks=system_blocks,
        messages=messages,
        tools=tools,
        tool_choice=_normalize_anthropic_tool_choice(payload.get("tool_choice")),
        sampling=sampling,
        thinking=thinking_cfg,
        stream=bool(payload.get("stream", False)),
        include_usage=True,
    )


def estimate_anthropic_input_tokens(payload: dict[str, Any]) -> int:
    """Deterministic token estimator for /v1/messages/count_tokens."""
    serialized_parts: list[str] = _extract_system_blocks(payload.get("system"))
    raw_messages = payload.get("messages")
    if isinstance(raw_messages, list):
        for msg in raw_messages:
            if isinstance(msg, dict):
                serialized_parts.append(json.dumps(msg, ensure_ascii=False))
    raw_tools = payload.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        serialized_parts.append(json.dumps(raw_tools, ensure_ascii=False))
    total_chars = sum(len(part) for part in serialized_parts)
    return max(1, math.ceil(total_chars / 4))


def _map_anthropic_stop_reason(stop_reason: str) -> str:
    if stop_reason in ("end_turn", "max_tokens", "stop_sequence", "tool_use"):
        return stop_reason
    return "end_turn"


def chunks_to_anthropic_message_response(
    chunks: list[CanonicalStreamChunk],
    request: CanonicalInferenceRequest,
    *,
    thinking_secret: str,
    resolved_model: str | None = None,
) -> dict[str, Any]:
    """Assemble CanonicalStreamChunk sequence into a non-streaming Anthropic Message JSON."""
    model_name = resolved_model or request.model_alias
    blocks: dict[int, dict[str, Any]] = {}
    stop_reason = "end_turn"
    input_tokens = 0
    output_tokens = 0

    for chunk in chunks:
        if isinstance(chunk, StreamStart):
            input_tokens = chunk.input_tokens
        elif isinstance(chunk, BlockStart):
            if chunk.block_type == "thinking":
                blocks[chunk.index] = {"type": "thinking", "thinking": "", "signature": ""}
            elif chunk.block_type == "text":
                blocks[chunk.index] = {"type": "text", "text": ""}
            elif chunk.block_type == "tool_use":
                blocks[chunk.index] = {
                    "type": "tool_use",
                    "id": chunk.tool_id or f"toolu_{chunk.index}",
                    "name": chunk.tool_name or "",
                    "_raw_json": "",
                }
        elif isinstance(chunk, ThinkingDelta):
            blk = blocks.setdefault(
                chunk.index,
                {"type": "thinking", "thinking": "", "signature": ""},
            )
            blk["thinking"] += chunk.thinking
        elif isinstance(chunk, ThinkingSignature):
            blk = blocks.setdefault(
                chunk.index,
                {"type": "thinking", "thinking": "", "signature": ""},
            )
            blk["signature"] = chunk.signature
        elif isinstance(chunk, TextDelta):
            blk = blocks.setdefault(chunk.index, {"type": "text", "text": ""})
            blk["text"] += chunk.text
        elif isinstance(chunk, ToolInputDelta):
            blk = blocks.setdefault(
                chunk.index,
                {"type": "tool_use", "id": f"toolu_{chunk.index}", "name": "", "_raw_json": ""},
            )
            blk["_raw_json"] += chunk.partial_json
        elif isinstance(chunk, StreamEnd):
            stop_reason = _map_anthropic_stop_reason(chunk.stop_reason)
            input_tokens = chunk.usage.input_tokens
            output_tokens = chunk.usage.output_tokens

    ordered_content: list[dict[str, Any]] = []
    for idx in sorted(blocks):
        blk = dict(blocks[idx])
        if blk.get("type") == "thinking":
            if not blk.get("signature"):
                blk["signature"] = sign_thinking_block(str(blk["thinking"]), thinking_secret)
        elif blk.get("type") == "tool_use":
            raw_json = str(blk.pop("_raw_json", "{}")) or "{}"
            try:
                parsed = json.loads(raw_json)
            except json.JSONDecodeError:
                parsed = {"raw": raw_json}
            blk["input"] = parsed if isinstance(parsed, dict) else {"value": parsed}
        ordered_content.append(blk)

    return {
        "id": f"msg_{request.request_id}",
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": ordered_content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    }


async def _raw_anthropic_messages_sse(
    chunks: AsyncIterator[CanonicalStreamChunk],
    request: CanonicalInferenceRequest,
    thinking_secret: str,
    resolved_model: str,
) -> AsyncIterator[str]:
    message_id = f"msg_{request.request_id}"
    started = False
    thinking_buffers: dict[int, list[str]] = {}
    thinking_signed: set[int] = set()
    open_blocks: set[int] = set()
    ended = False

    def _emit(event_name: str, payload: dict[str, Any]) -> str:
        return format_sse_event(json.dumps(payload, ensure_ascii=False), event=event_name)

    def _message_start_frame(input_tokens: int) -> str:
        return _emit(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": resolved_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                },
            },
        )

    async for chunk in chunks:
        if isinstance(chunk, StreamStart):
            if not started:
                started = True
                yield _message_start_frame(chunk.input_tokens)
        elif isinstance(chunk, BlockStart):
            if not started:
                started = True
                yield _message_start_frame(0)
            open_blocks.add(chunk.index)
            if chunk.block_type == "thinking":
                thinking_buffers[chunk.index] = []
                content_block: dict[str, Any] = {"type": "thinking", "thinking": ""}
            elif chunk.block_type == "tool_use":
                content_block = {
                    "type": "tool_use",
                    "id": chunk.tool_id or f"toolu_{chunk.index}",
                    "name": chunk.tool_name or "",
                    "input": {},
                }
            else:
                content_block = {"type": "text", "text": ""}
            yield _emit(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": chunk.index,
                    "content_block": content_block,
                },
            )
        elif isinstance(chunk, ThinkingDelta):
            thinking_buffers.setdefault(chunk.index, []).append(chunk.thinking)
            yield _emit(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": chunk.index,
                    "delta": {"type": "thinking_delta", "thinking": chunk.thinking},
                },
            )
        elif isinstance(chunk, ThinkingSignature):
            thinking_signed.add(chunk.index)
            yield _emit(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": chunk.index,
                    "delta": {"type": "signature_delta", "signature": chunk.signature},
                },
            )
        elif isinstance(chunk, TextDelta):
            yield _emit(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": chunk.index,
                    "delta": {"type": "text_delta", "text": chunk.text},
                },
            )
        elif isinstance(chunk, ToolInputDelta):
            yield _emit(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": chunk.index,
                    "delta": {"type": "input_json_delta", "partial_json": chunk.partial_json},
                },
            )
        elif isinstance(chunk, BlockStop):
            # Ensure every thinking block emits a local HMAC-SHA256 signature_delta before stop.
            if chunk.index in thinking_buffers and chunk.index not in thinking_signed:
                full_thinking = "".join(thinking_buffers[chunk.index])
                sig = sign_thinking_block(full_thinking, thinking_secret)
                thinking_signed.add(chunk.index)
                yield _emit(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": chunk.index,
                        "delta": {"type": "signature_delta", "signature": sig},
                    },
                )
            open_blocks.discard(chunk.index)
            yield _emit(
                "content_block_stop",
                {"type": "content_block_stop", "index": chunk.index},
            )
        elif isinstance(chunk, StreamEnd):
            # Close any dangling blocks safely before message_delta.
            for open_idx in sorted(open_blocks):
                if open_idx in thinking_buffers and open_idx not in thinking_signed:
                    full_thinking = "".join(thinking_buffers[open_idx])
                    sig = sign_thinking_block(full_thinking, thinking_secret)
                    thinking_signed.add(open_idx)
                    yield _emit(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": open_idx,
                            "delta": {"type": "signature_delta", "signature": sig},
                        },
                    )
                yield _emit("content_block_stop", {"type": "content_block_stop", "index": open_idx})
            open_blocks.clear()

            yield _emit(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": _map_anthropic_stop_reason(chunk.stop_reason),
                        "stop_sequence": None,
                    },
                    "usage": {"output_tokens": chunk.usage.output_tokens},
                },
            )
            yield _emit("message_stop", {"type": "message_stop"})
            ended = True
        elif isinstance(chunk, StreamError):
            yield _emit(
                "error",
                {
                    "type": "error",
                    "error": {"type": chunk.error_type, "message": chunk.message},
                },
            )

    if started and not ended:
        yield _emit(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 0},
            },
        )
        yield _emit("message_stop", {"type": "message_stop"})


def stream_anthropic_messages_sse(
    chunks: AsyncIterator[CanonicalStreamChunk],
    request: CanonicalInferenceRequest,
    *,
    thinking_secret: str,
    resolved_model: str | None = None,
    keepalive_interval_sec: float = 15.0,
) -> AsyncIterator[str]:
    """Stream exact Anthropic /v1/messages SSE event sequence with ``event: ping`` keepalive."""
    raw = _raw_anthropic_messages_sse(
        chunks,
        request,
        thinking_secret,
        resolved_model or request.model_alias,
    )
    return with_sse_keepalive(
        raw,
        keepalive_interval_sec=keepalive_interval_sec,
        keepalive_frame=ANTHROPIC_PING_FRAME,
    )
