# SPDX-License-Identifier: Apache-2.0
"""Real-Time Rolling Overflow Budget Guard (80% Warn / 100% HTTP 429) & Flapping Circuit Breaker."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    http_status: int
    warning: bool
    reason: str
    spend_last_min_usd: float
    spend_last_day_usd: float
    cap_per_min_usd: float
    cap_per_day_usd: float


class OverflowBudgetGuard:
    """Enforces rolling 1-minute and 24-hour Overflow API spend caps.

    - Reaches warning threshold at ``warning_ratio`` (default ``80%``).
    - Hard-blocks with HTTP ``429`` at ``100%`` of either rolling cap.
    """

    def __init__(
        self,
        *,
        cap_usd_per_min: float = 5.0,
        cap_usd_per_day: float = 50.0,
        warning_ratio: float = 0.80,
    ) -> None:
        if cap_usd_per_min < 0.0 or cap_usd_per_day < 0.0:
            raise ValueError("Budget caps must be >= 0.0")
        self.cap_usd_per_min = cap_usd_per_min
        self.cap_usd_per_day = cap_usd_per_day
        self.warning_ratio = warning_ratio
        self._min_entries: deque[tuple[float, float]] = deque()
        self._day_entries: deque[tuple[float, float]] = deque()
        self._session_total_usd: float = 0.0

    def _prune(self, now: float) -> None:
        min_cutoff = now - 60.0
        while self._min_entries and self._min_entries[0][0] < min_cutoff:
            self._min_entries.popleft()
        day_cutoff = now - 86400.0
        while self._day_entries and self._day_entries[0][0] < day_cutoff:
            self._day_entries.popleft()

    def spend_last_min_usd(self, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        return round(sum(amount for _, amount in self._min_entries), 6)

    def spend_last_day_usd(self, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        return round(sum(amount for _, amount in self._day_entries), 6)

    @property
    def spend_session_usd(self) -> float:
        return round(self._session_total_usd, 6)

    def check_and_record(
        self,
        estimated_usd: float,
        *,
        now: float | None = None,
    ) -> BudgetDecision:
        """Check rolling 1-min & daily budgets; reserve ``estimated_usd`` if allowed."""
        if estimated_usd < 0.0:
            raise ValueError("estimated_usd must be >= 0.0")
        ts = time.monotonic() if now is None else now
        self._prune(ts)

        cur_min = sum(amount for _, amount in self._min_entries)
        cur_day = sum(amount for _, amount in self._day_entries)

        if self.cap_usd_per_min > 0.0 and (cur_min + estimated_usd) > self.cap_usd_per_min:
            return BudgetDecision(
                allowed=False,
                http_status=429,
                warning=True,
                reason="budget_cap_per_min_exceeded",
                spend_last_min_usd=round(cur_min, 6),
                spend_last_day_usd=round(cur_day, 6),
                cap_per_min_usd=self.cap_usd_per_min,
                cap_per_day_usd=self.cap_usd_per_day,
            )

        if self.cap_usd_per_day > 0.0 and (cur_day + estimated_usd) > self.cap_usd_per_day:
            return BudgetDecision(
                allowed=False,
                http_status=429,
                warning=True,
                reason="budget_cap_per_day_exceeded",
                spend_last_min_usd=round(cur_min, 6),
                spend_last_day_usd=round(cur_day, 6),
                cap_per_min_usd=self.cap_usd_per_min,
                cap_per_day_usd=self.cap_usd_per_day,
            )

        self._min_entries.append((ts, estimated_usd))
        self._day_entries.append((ts, estimated_usd))
        self._session_total_usd += estimated_usd

        new_min = cur_min + estimated_usd
        new_day = cur_day + estimated_usd
        warn_min = self.cap_usd_per_min > 0.0 and (new_min / self.cap_usd_per_min) >= self.warning_ratio
        warn_day = self.cap_usd_per_day > 0.0 and (new_day / self.cap_usd_per_day) >= self.warning_ratio
        warning = warn_min or warn_day
        return BudgetDecision(
            allowed=True,
            http_status=200,
            warning=warning,
            reason="budget_warning_80pct" if warning else "budget_ok",
            spend_last_min_usd=round(new_min, 6),
            spend_last_day_usd=round(new_day, 6),
            cap_per_min_usd=self.cap_usd_per_min,
            cap_per_day_usd=self.cap_usd_per_day,
        )


class FlappingCircuitBreaker:
    """Halts Spot relaunch storms when >= 3 Spot reclaims occur within a rolling 60-minute window."""

    def __init__(
        self,
        *,
        max_reclaims: int = 3,
        window_sec: float = 3600.0,
    ) -> None:
        if max_reclaims < 1:
            raise ValueError("max_reclaims must be >= 1")
        self.max_reclaims = max_reclaims
        self.window_sec = window_sec
        self._reclaims: deque[float] = deque()
        self._manually_tripped = False

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._reclaims and self._reclaims[0] < cutoff:
            self._reclaims.popleft()

    def record_reclaim(self, now: float | None = None) -> bool:
        """Record a Spot reclamation timestamp; returns True if circuit breaker is now tripped."""
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        self._reclaims.append(ts)
        return self.is_tripped(ts)

    def is_tripped(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        return self._manually_tripped or (len(self._reclaims) >= self.max_reclaims)

    def can_launch_replacement(self, now: float | None = None) -> bool:
        return not self.is_tripped(now)

    def reclaim_count_in_window(self, now: float | None = None) -> int:
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        return len(self._reclaims)

    def reset(self) -> None:
        self._reclaims.clear()
        self._manually_tripped = False
