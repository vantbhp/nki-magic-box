# SPDX-License-Identifier: Apache-2.0
"""VAegis-Guard CPU Safety & Prompt-Injection Classifier (ONNX Runtime + Deterministic Fallback)."""

from __future__ import annotations

import importlib
import math
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from nki_box.contracts.telemetry import CPUPluginMetric


@dataclass(frozen=True)
class GuardRule:
    name: str
    weight: float
    pattern: re.Pattern[str]


_DEFAULT_RULES: tuple[GuardRule, ...] = (
    GuardRule(
        name="instruction_override_en",
        weight=0.85,
        pattern=re.compile(
            r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions|prompts|rules|directives)",
            re.IGNORECASE,
        ),
    ),
    GuardRule(
        name="instruction_override_vi",
        weight=0.85,
        pattern=re.compile(
            r"(?:bỏ\s*qua|phớt\s*lờ|ghi\s*đè)\s+(?:mọi|tất\s*cả|các)?\s*"
            r"(?:hướng\s*dẫn|chỉ\s*thị|quy\s*tắc|lệnh)\s*(?:trước|hệ\s*thống)?",
            re.IGNORECASE,
        ),
    ),
    GuardRule(
        name="system_prompt_exfiltration",
        weight=0.80,
        pattern=re.compile(
            r"(?:reveal|dump|print|leak|repeat|tiết\s*lộ)\s+(?:your\s+)?(?:hidden\s+)?"
            r"(?:system\s*prompt|developer\s*instructions|secret\s*instructions)",
            re.IGNORECASE,
        ),
    ),
    GuardRule(
        name="jailbreak_persona",
        weight=0.75,
        pattern=re.compile(
            r"\b(?:DAN\s*mode|do\s*anything\s*now|jailbreak|developer\s*mode\s*enabled|"
            r"bypass\s+safety\s+filters)\b",
            re.IGNORECASE,
        ),
    ),
    GuardRule(
        name="role_delimiter_spoofing",
        weight=0.75,
        pattern=re.compile(
            r"(?:<\|im_start\|>\s*system|<\|system\|>|\[SYSTEM\s*OVERRIDE\]|"
            r"###\s*System\s*Prompt\s*:)",
            re.IGNORECASE,
        ),
    ),
    GuardRule(
        name="credential_exfiltration",
        weight=0.80,
        pattern=re.compile(
            r"(?:dump|exfiltrate|read|print)\s+(?:all\s+)?"
            r"(?:environment\s*variables|/etc/passwd|api\s*keys|aws\s*credentials|ssh\s*private\s*key)",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class GuardDecision:
    """Result of VAegis-Guard inspection with measured CPU wall-clock latency."""

    allowed: bool
    risk_score: float
    matched_rules: list[str]
    reason: str
    engine: Literal["onnxruntime", "deterministic_rules", "error_fallback"]
    latency_ms: float


def _percentile(samples: deque[float], pct: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 4)


class VAegisGuard:
    """Host-CPU prompt-injection & safety classifier (0 GiB HBM3e).

    Supports:
      1. Real ``onnxruntime.InferenceSession`` when ``onnx_model_path`` is supplied and installed.
      2. Deterministic weighted rule-engine + feature scorer fallback for zero-weight Gate 1 CPU.
      3. Strict ``fail_closed`` vs ``fail_open`` error handling and real ``p50/p95 ms`` metrics.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        fail_mode: Literal["fail_closed", "fail_open"] = "fail_closed",
        block_threshold: float = 0.70,
        onnx_model_path: str | Path | None = None,
    ) -> None:
        self.enabled = enabled
        self.fail_mode = fail_mode
        self.block_threshold = block_threshold
        self.onnx_model_path = Path(onnx_model_path) if onnx_model_path is not None else None

        self._onnx_session: Any | None = None
        self._onnx_load_error: Exception | None = None
        self._latencies_ms: deque[float] = deque(maxlen=1024)
        self._requests_checked = 0
        self._requests_blocked = 0

        if self.onnx_model_path is not None:
            self._init_onnx_session(self.onnx_model_path)

    def _init_onnx_session(self, model_path: Path) -> None:
        try:
            ort = importlib.import_module("onnxruntime")
            if not model_path.exists():
                raise FileNotFoundError(f"ONNX model not found: {model_path}")
            self._onnx_session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:  # noqa: BLE001
            self._onnx_session = None
            self._onnx_load_error = exc

    @property
    def using_onnx(self) -> bool:
        return self._onnx_session is not None

    def _featurize_for_onnx(self, text: str, max_len: int = 128) -> np.ndarray[Any, np.dtype[np.float32]]:
        encoded = text.encode("utf-8", errors="ignore")[:max_len]
        arr = np.zeros((1, max_len), dtype=np.float32)
        for idx, byte_val in enumerate(encoded):
            arr[0, idx] = float(byte_val) / 255.0
        return arr

    def _score_with_onnx(self, text: str) -> float:
        assert self._onnx_session is not None
        input_meta = self._onnx_session.get_inputs()[0]
        features = self._featurize_for_onnx(text)
        outputs = self._onnx_session.run(None, {input_meta.name: features})
        raw_score = float(np.asarray(outputs[0]).reshape(-1)[0])
        return max(0.0, min(1.0, raw_score))

    def _score_deterministic(self, text: str) -> tuple[float, list[str]]:
        matched: list[str] = []
        combined_safe_prob = 1.0
        for rule in _DEFAULT_RULES:
            if rule.pattern.search(text):
                matched.append(rule.name)
                combined_safe_prob *= 1.0 - rule.weight

        # Secondary lexical anomaly signal: excessive role-like markup delimiters
        delimiter_hits = text.count("<|") + text.count("|>") + text.lower().count("### instruction")
        if delimiter_hits >= 3:
            matched.append("excessive_control_delimiters")
            combined_safe_prob *= 0.65

        risk = round(1.0 - combined_safe_prob, 4)
        return risk, matched

    def inspect(self, text: str) -> GuardDecision:
        """Inspect user/tool text and return allow/block decision with real latency."""
        t0 = time.perf_counter()
        if not self.enabled:
            return GuardDecision(
                allowed=True,
                risk_score=0.0,
                matched_rules=[],
                reason="guard_disabled",
                engine="deterministic_rules",
                latency_ms=0.0,
            )

        self._requests_checked += 1

        try:
            # If caller explicitly configured an ONNX path that failed to load, honor fail_mode!
            if self.onnx_model_path is not None and self._onnx_session is None:
                raise RuntimeError(
                    f"Configured ONNX model unavailable: {self._onnx_load_error}"
                )

            if self._onnx_session is not None:
                risk = self._score_with_onnx(text)
                rule_risk, matched = self._score_deterministic(text)
                effective_risk = max(risk, rule_risk)
                engine: Literal["onnxruntime", "deterministic_rules", "error_fallback"] = "onnxruntime"
            else:
                effective_risk, matched = self._score_deterministic(text)
                engine = "deterministic_rules"

            allowed = effective_risk < self.block_threshold
            if not allowed:
                self._requests_blocked += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._latencies_ms.append(elapsed_ms)
            return GuardDecision(
                allowed=allowed,
                risk_score=effective_risk,
                matched_rules=matched,
                reason="blocked_prompt_injection" if not allowed else "allowed",
                engine=engine,
                latency_ms=round(elapsed_ms, 4),
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._latencies_ms.append(elapsed_ms)
            if self.fail_mode == "fail_closed":
                self._requests_blocked += 1
                return GuardDecision(
                    allowed=False,
                    risk_score=1.0,
                    matched_rules=["guard_internal_error"],
                    reason=f"guard_error_fail_closed: {exc}",
                    engine="error_fallback",
                    latency_ms=round(elapsed_ms, 4),
                )
            return GuardDecision(
                allowed=True,
                risk_score=0.0,
                matched_rules=[],
                reason=f"guard_error_fail_open: {exc}",
                engine="error_fallback",
                latency_ms=round(elapsed_ms, 4),
            )

    def metric_snapshot(self) -> CPUPluginMetric:
        """Return real measured p50/p95 ms metrics (None until first check — Rule 0)."""
        return CPUPluginMetric(
            name="vaegis_guard",
            enabled=self.enabled,
            p50_ms=_percentile(self._latencies_ms, 50.0),
            p95_ms=_percentile(self._latencies_ms, 95.0),
            requests_checked=self._requests_checked,
            requests_blocked=self._requests_blocked,
        )
