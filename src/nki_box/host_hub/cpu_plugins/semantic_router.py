# SPDX-License-Identifier: Apache-2.0
"""CPU-only deterministic Semantic Router (0 GiB HBM3e)."""

from __future__ import annotations

import math
import re
import time
from collections import deque
from dataclasses import dataclass

from nki_box.contracts.ir import (
    CanonicalInferenceRequest,
    PoolConfig,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
)
from nki_box.contracts.placement import PoolRole
from nki_box.contracts.telemetry import CPUPluginMetric

_REASONING_KEYWORDS = re.compile(
    r"\b("
    r"prove|theorem|algorithm|architecture|refactor|debug|traceback|stack\s*trace|"
    r"complexity|kubernetes|terraform|sql|postgres|optimize|benchmark|kernel|cuda|nki|"
    r"step[\s-]by[\s-]step|chain[\s-]of[\s-]thought|derive|formal|compiler|async|"
    r"phân\s*tích\s*sâu|chứng\s*minh|tối\s*ưu|kiến\s*trúc|gỡ\s*lỗi"
    r")\b",
    re.IGNORECASE,
)

_CODE_FENCE_OR_SYNTAX = re.compile(r"(```|def\s+\w+\(|class\s+\w+|SELECT\s+.+\s+FROM|fn\s+\w+\()", re.IGNORECASE)

_EMBED_OR_VISION_KEYWORDS = re.compile(
    r"\b(embed|embedding|vectorize|rerank|similarity|ocr|image\s*caption|vision|bge-m3)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RoutingDecision:
    """Deterministic routing outcome for a CanonicalInferenceRequest."""

    pool_id: str
    model_id: str
    reason: str
    latency_ms: float


def _percentile(samples: deque[float], pct: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 4)


def _extract_request_text(request: CanonicalInferenceRequest) -> str:
    chunks: list[str] = list(request.system_blocks)
    for msg in request.messages:
        for part in msg.parts:
            if isinstance(part, TextPart):
                chunks.append(part.text)
            elif isinstance(part, ThinkingPart):
                chunks.append(part.thinking)
            elif isinstance(part, ToolCallPart):
                chunks.append(part.name)
                chunks.append(part.arguments_json)
            elif isinstance(part, ToolResultPart):
                chunks.append(part.content)
    return "\n".join(chunks)


class SemanticRouter:
    """Deterministic Host-CPU semantic router selecting pool_a / pool_b / pool_c (0 GiB HBM3e).

    Routing policy for ``model_alias == "auto"``:
      1. Embeddings / vision / rerank cues -> pool with ``embeddings`` / ``vision`` capability (``pool_c``).
      2. Thinking enabled, code/reasoning cues, multi-tool orchestration, or long context
         (>= 4096 chars) -> flagship reasoning pool (``pool_a``).
      3. General concise chat / fast queries -> high-throughput workhorse pool (``pool_b``).
    Explicit pool_id or model_id aliases bypass heuristics and bind directly to that pool.
    """

    def __init__(
        self,
        pools: list[PoolConfig],
        *,
        enabled: bool = True,
        long_context_char_threshold: int = 4096,
    ) -> None:
        if not pools:
            raise ValueError("SemanticRouter requires at least one configured pool")
        self._pools = list(pools)
        self._by_pool_id = {p.pool_id: p for p in pools}
        self._by_model_id = {p.model_id: p for p in pools}
        self._by_hf_repo = {p.hf_repo: p for p in pools}
        self.enabled = enabled
        self.long_context_char_threshold = long_context_char_threshold
        self._latencies_ms: deque[float] = deque(maxlen=1024)
        self._requests_checked = 0

    def _find_pool(
        self,
        *,
        preferred_id: str | None = None,
        role: PoolRole | None = None,
        capability: str | None = None,
    ) -> PoolConfig | None:
        if preferred_id and preferred_id in self._by_pool_id:
            return self._by_pool_id[preferred_id]
        if role is not None:
            for pool in self._pools:
                if pool.role == role:
                    return pool
        if capability is not None:
            for pool in self._pools:
                if capability in pool.capabilities:
                    return pool
        return None

    def route(
        self,
        request: CanonicalInferenceRequest,
        *,
        capability_hint: str | None = None,
    ) -> RoutingDecision:
        """Select the target pool for ``request`` and record measured CPU routing latency."""
        t0 = time.perf_counter()
        self._requests_checked += 1

        alias = request.model_alias.strip()
        if alias in self._by_pool_id:
            pool = self._by_pool_id[alias]
            return self._finish(pool, "explicit_pool_id", t0)
        if alias in self._by_model_id:
            pool = self._by_model_id[alias]
            return self._finish(pool, "explicit_model_id", t0)
        if alias in self._by_hf_repo:
            pool = self._by_hf_repo[alias]
            return self._finish(pool, "explicit_hf_repo", t0)

        if capability_hint in ("embeddings", "vision", "rerank"):
            embed_pool = (
                self._find_pool(capability=capability_hint)
                or self._find_pool(preferred_id="pool_c", role=PoolRole.SHARED_ACCEL_SANDBOX)
                or self._pools[-1]
            )
            return self._finish(embed_pool, f"capability_hint:{capability_hint}", t0)

        if not self.enabled or alias.lower() != "auto":
            default_pool = self._find_pool(preferred_id="pool_b") or self._pools[0]
            reason = "router_disabled_default" if not self.enabled else "fallback_default_pool"
            return self._finish(default_pool, reason, t0)

        full_text = _extract_request_text(request)

        # 1. Embeddings / vision / rerank intents -> pool_c
        if _EMBED_OR_VISION_KEYWORDS.search(full_text):
            pool_c = (
                self._find_pool(capability="embeddings")
                or self._find_pool(capability="vision")
                or self._find_pool(preferred_id="pool_c", role=PoolRole.SHARED_ACCEL_SANDBOX)
            )
            if pool_c is not None:
                return self._finish(pool_c, "semantic_embeddings_or_vision", t0)

        # 2. Reasoning / thinking / coding / long-context / multi-tool -> pool_a
        needs_flagship = (
            request.thinking.enabled
            or len(full_text) >= self.long_context_char_threshold
            or len(request.tools) >= 2
            or bool(_REASONING_KEYWORDS.search(full_text))
            or bool(_CODE_FENCE_OR_SYNTAX.search(full_text))
        )
        if needs_flagship:
            pool_a = (
                self._find_pool(preferred_id="pool_a", role=PoolRole.FLAGSHIP_REASONING)
                or self._find_pool(capability="reasoning")
                or self._pools[0]
            )
            return self._finish(pool_a, "semantic_flagship_reasoning", t0)

        # 3. Fast general chat -> pool_b
        pool_b = (
            self._find_pool(preferred_id="pool_b", role=PoolRole.HIGH_THROUGHPUT_WORKHORSE)
            or self._find_pool(capability="fast")
            or self._pools[0]
        )
        return self._finish(pool_b, "semantic_general_fast", t0)

    def _finish(self, pool: PoolConfig, reason: str, t0: float) -> RoutingDecision:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._latencies_ms.append(elapsed_ms)
        return RoutingDecision(
            pool_id=pool.pool_id,
            model_id=pool.model_id,
            reason=reason,
            latency_ms=round(elapsed_ms, 4),
        )

    def metric_snapshot(self) -> CPUPluginMetric:
        """Export real measured latencies (None when unchecked — Rule 0)."""
        return CPUPluginMetric(
            name="semantic_router",
            enabled=self.enabled,
            p50_ms=_percentile(self._latencies_ms, 50.0),
            p95_ms=_percentile(self._latencies_ms, 95.0),
            requests_checked=self._requests_checked,
            requests_blocked=0,
        )
