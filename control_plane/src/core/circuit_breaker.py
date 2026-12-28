# SPDX-License-Identifier: Apache-2.0
"""Per-Provider 3-State Circuit Breaker (CLOSED / OPEN / HALF_OPEN) & Overflow Cascade."""

from __future__ import annotations

import time
from enum import StrEnum


class CircuitState(StrEnum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class AllProvidersUnavailableError(RuntimeError):
    """Raised when every Overflow provider in the cascade is OPEN or failed (HTTP 503)."""


class ProviderCircuitBreaker:
    """3-state circuit breaker protecting a single external Overflow provider."""

    def __init__(
        self,
        provider_name: str,
        *,
        failure_threshold: int = 3,
        recovery_timeout_sec: float = 30.0,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.provider_name = provider_name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_sec = recovery_timeout_sec
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at_monotonic: float | None = None

    def state(self, now: float | None = None) -> CircuitState:
        ts = time.monotonic() if now is None else now
        if (
            self._state == CircuitState.OPEN
            and self._opened_at_monotonic is not None
            and (ts - self._opened_at_monotonic) >= self.recovery_timeout_sec
        ):
            self._state = CircuitState.HALF_OPEN
        return self._state

    def allow_request(self, now: float | None = None) -> bool:
        return self.state(now) in (CircuitState.CLOSED, CircuitState.HALF_OPEN)

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._opened_at_monotonic = None
        self._state = CircuitState.CLOSED

    def record_failure(self, now: float | None = None) -> CircuitState:
        ts = time.monotonic() if now is None else now
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
            self._opened_at_monotonic = ts
            self._consecutive_failures = self.failure_threshold
            return self._state

        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at_monotonic = ts
        return self._state


class OverflowCascade:
    """Manages ordered provider failover cascade (e.g., ``bedrock`` -> ``openrouter`` -> 503)."""

    def __init__(
        self,
        provider_order: list[str],
        *,
        failure_threshold: int = 3,
        recovery_timeout_sec: float = 30.0,
    ) -> None:
        self.provider_order = list(provider_order)
        self.breakers: dict[str, ProviderCircuitBreaker] = {
            name: ProviderCircuitBreaker(
                name,
                failure_threshold=failure_threshold,
                recovery_timeout_sec=recovery_timeout_sec,
            )
            for name in self.provider_order
        }

    def available_providers(self, now: float | None = None) -> list[str]:
        return [
            name
            for name in self.provider_order
            if self.breakers[name].allow_request(now)
        ]

    def record_success(self, provider: str) -> None:
        if provider in self.breakers:
            self.breakers[provider].record_success()

    def record_failure(self, provider: str, now: float | None = None) -> CircuitState:
        if provider not in self.breakers:
            raise KeyError(f"Unknown provider: {provider}")
        return self.breakers[provider].record_failure(now)

    def states_snapshot(self, now: float | None = None) -> dict[str, str]:
        return {name: brk.state(now).value for name, brk in self.breakers.items()}
