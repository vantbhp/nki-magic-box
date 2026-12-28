# SPDX-License-Identifier: Apache-2.0
"""Dual-Protocol OpenAI + Anthropic Gateway for NKI Magic Box."""

from nki_box.gateway.anthropic_adapter import (
    chunks_to_anthropic_message_response,
    estimate_anthropic_input_tokens,
    parse_anthropic_messages_request,
    sign_thinking_block,
    stream_anthropic_messages_sse,
    verify_thinking_signature,
)
from nki_box.gateway.app import (
    BackendRunner,
    DeterministicSimRunner,
    GatewayRuntime,
    create_gateway_app,
)
from nki_box.gateway.metrics import GatewayMetrics
from nki_box.gateway.openai_adapter import (
    EmbeddingsRequest,
    build_openai_embeddings_response,
    chunks_to_openai_chat_response,
    chunks_to_openai_completion_response,
    parse_openai_chat_request,
    parse_openai_completion_request,
    parse_openai_embeddings_request,
    stream_openai_chat_sse,
    stream_openai_completion_sse,
)
from nki_box.gateway.sse import (
    ANTHROPIC_PING_FRAME,
    OPENAI_KEEPALIVE_FRAME,
    TransparencyHeaders,
    format_sse_event,
    with_sse_keepalive,
)
from nki_box.gateway.telemetry_routes import GatewayTelemetryState, create_telemetry_router

__all__ = [
    "ANTHROPIC_PING_FRAME",
    "BackendRunner",
    "DeterministicSimRunner",
    "EmbeddingsRequest",
    "GatewayMetrics",
    "GatewayRuntime",
    "GatewayTelemetryState",
    "OPENAI_KEEPALIVE_FRAME",
    "TransparencyHeaders",
    "build_openai_embeddings_response",
    "chunks_to_anthropic_message_response",
    "chunks_to_openai_chat_response",
    "chunks_to_openai_completion_response",
    "create_gateway_app",
    "create_telemetry_router",
    "estimate_anthropic_input_tokens",
    "format_sse_event",
    "parse_anthropic_messages_request",
    "parse_openai_chat_request",
    "parse_openai_completion_request",
    "parse_openai_embeddings_request",
    "sign_thinking_block",
    "stream_anthropic_messages_sse",
    "stream_openai_chat_sse",
    "stream_openai_completion_sse",
    "verify_thinking_signature",
    "with_sse_keepalive",
]
