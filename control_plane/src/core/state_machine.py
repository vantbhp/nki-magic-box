# SPDX-License-Identifier: Apache-2.0
"""Authoritative 6-State Spot Lifecycle FSM, HMAC Anti-Replay Verifier, and 3-Step Failover."""

from __future__ import annotations

import hashlib
import hmac
import math
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime

from nki_box.contracts.telemetry import SpotState


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def compute_webhook_signature(payload_bytes: bytes, timestamp_unix: int, secret: str) -> str:
    """Compute canonical ``sha256=<hex>`` HMAC over ``<timestamp>.<payload>``."""
    signing_input = f"{timestamp_unix}.".encode() + payload_bytes
    digest = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class WebhookAuthError(PermissionError):
    """Raised when an internal worker webhook fails HMAC or anti-replay validation."""


class WebhookVerifier:
    """HMAC-SHA256 + timestamp skew + nonce replay verifier for worker->control-plane webhooks."""

    def __init__(self, secret: str, *, max_skew_sec: int = 300) -> None:
        if not secret:
            raise ValueError("WebhookVerifier requires a non-empty shared secret")
        self._secret = secret
        self.max_skew_sec = max_skew_sec
        self._seen_nonces: dict[str, int] = {}

    def _evict_expired(self, now_unix: int) -> None:
        cutoff = now_unix - self.max_skew_sec
        expired = [k for k, ts in self._seen_nonces.items() if ts < cutoff]
        for key in expired:
            del self._seen_nonces[key]

    def verify(
        self,
        *,
        payload_bytes: bytes,
        timestamp_header: str | None,
        signature_header: str | None,
        now_unix: int | None = None,
    ) -> int:
        """Verify HMAC signature and anti-replay guarantees; returns validated timestamp."""
        if not timestamp_header or not signature_header:
            raise WebhookAuthError("Missing X-NKI-Timestamp or X-NKI-Signature header")
        try:
            ts = int(timestamp_header)
        except ValueError as exc:
            raise WebhookAuthError("Malformed X-NKI-Timestamp header") from exc

        now = int(time.time()) if now_unix is None else now_unix
        if abs(now - ts) > self.max_skew_sec:
            raise WebhookAuthError(
                f"Timestamp skew exceeds {self.max_skew_sec}s anti-replay window"
            )

        expected = compute_webhook_signature(payload_bytes, ts, self._secret)
        if not hmac.compare_digest(expected, signature_header.strip()):
            raise WebhookAuthError("Invalid HMAC-SHA256 webhook signature")

        self._evict_expired(now)
        nonce_key = f"{ts}:{signature_header.strip()}"
        if nonce_key in self._seen_nonces:
            raise WebhookAuthError("Replayed webhook rejected by anti-replay cache")
        self._seen_nonces[nonce_key] = ts
        return ts


@dataclass(frozen=True)
class TransitionResult:
    previous_state: SpotState
    current_state: SpotState
    changed: bool
    reason: str
    instance_id: str | None


class SpotStateMachine:
    """Authoritative Layer 3A 6-state Spot Lifecycle FSM aligned with 3-Step Tiered Failover.

    States:
      - ``WARM_SPOT``: Primary ``trn2`` Spot serving live traffic.
      - ``DRAINING_2MIN``: Step 1 (0-90s) IMDSv2 termination received; existing in-flight streams
        remain pinned to ``trn2`` while NEW requests route to Overflow.
      - ``OVERFLOW_ACTIVE``: Step 2 (1.5-6m) Primary drained or lost (3 missed heartbeats);
        100% traffic served via Overflow Bridge (Bedrock -> OpenRouter) through PII Firewall.
      - ``BOOTING_REPLACEMENT``: Replacement ``trn2`` Spot instance provisioning.
      - ``HYDRATING_NEFF``: Replacement hydrating precompiled ``.neff`` + weights from S3 VPC EP.
      - ``SIMULATION``: Gate-1 CPU simulation mode (no physical AWS Spot instance).
    """

    def __init__(
        self,
        *,
        initial_state: SpotState = SpotState.WARM_SPOT,
        instance_id: str | None = None,
        drain_timeout_sec: int = 90,
        heartbeat_interval_sec: int = 5,
        missed_heartbeats_threshold: int = 3,
        max_events: int = 128,
    ) -> None:
        if drain_timeout_sec < 10 or drain_timeout_sec > 110:
            raise ValueError("drain_timeout_sec must be between 10 and 110 seconds")
        self._state = initial_state
        self.instance_id = instance_id
        self.drain_timeout_sec = drain_timeout_sec
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.missed_heartbeats_threshold = missed_heartbeats_threshold

        self._drain_started_monotonic: float | None = None
        self._drain_deadline_monotonic: float | None = None
        self._last_heartbeat_monotonic: float | None = None
        self._in_flight_reported: int = 0
        self._events: deque[dict[str, str]] = deque(maxlen=max_events)

        self._record_event(
            previous=initial_state,
            current=initial_state,
            reason="fsm_initialized",
            instance_id=instance_id,
        )

    @property
    def state(self) -> SpotState:
        return self._state

    @property
    def events(self) -> list[dict[str, str]]:
        return list(self._events)

    def should_route_new_to_primary(self) -> bool:
        """New requests route to primary trn2 only in WARM_SPOT or SIMULATION."""
        return self._state in (SpotState.WARM_SPOT, SpotState.SIMULATION)

    def allows_inflight_drain_on_primary(self) -> bool:
        """In-flight streams remain pinned to trn2 during WARM_SPOT and DRAINING_2MIN."""
        return self._state in (SpotState.WARM_SPOT, SpotState.DRAINING_2MIN, SpotState.SIMULATION)

    def drain_seconds_remaining(self, now_monotonic: float | None = None) -> int | None:
        if self._state != SpotState.DRAINING_2MIN or self._drain_deadline_monotonic is None:
            return None
        now = time.monotonic() if now_monotonic is None else now_monotonic
        return max(0, int(math.ceil(self._drain_deadline_monotonic - now)))

    def _record_event(
        self,
        *,
        previous: SpotState,
        current: SpotState,
        reason: str,
        instance_id: str | None,
    ) -> None:
        self._events.append(
            {
                "timestamp_utc": _utc_now_iso(),
                "previous_state": previous.value,
                "state": current.value,
                "reason": reason,
                "instance_id": instance_id or self.instance_id or "none",
            }
        )

    def _transition(
        self,
        target: SpotState,
        reason: str,
        *,
        instance_id: str | None = None,
    ) -> TransitionResult:
        prev = self._state
        changed = prev != target
        self._state = target
        if instance_id is not None:
            self.instance_id = instance_id
        if target != SpotState.DRAINING_2MIN:
            self._drain_started_monotonic = None
            self._drain_deadline_monotonic = None
        self._record_event(previous=prev, current=target, reason=reason, instance_id=self.instance_id)
        return TransitionResult(
            previous_state=prev,
            current_state=target,
            changed=changed,
            reason=reason,
            instance_id=self.instance_id,
        )

    def on_spot_signal(
        self,
        *,
        signal_type: str,
        instance_id: str,
        now_monotonic: float | None = None,
    ) -> TransitionResult:
        """Handle verified IMDSv2 rebalance or 2-minute Spot termination signal."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        if self._state in (SpotState.WARM_SPOT, SpotState.SIMULATION):
            self._drain_started_monotonic = now
            self._drain_deadline_monotonic = now + float(self.drain_timeout_sec)
            return self._transition(
                SpotState.DRAINING_2MIN,
                f"imds_signal:{signal_type}",
                instance_id=instance_id,
            )
        return TransitionResult(
            previous_state=self._state,
            current_state=self._state,
            changed=False,
            reason=f"signal_ignored_in_{self._state.value}",
            instance_id=instance_id,
        )

    def check_drain_completion(
        self,
        *,
        in_flight_requests: int,
        now_monotonic: float | None = None,
    ) -> TransitionResult:
        """Advance DRAINING_2MIN -> OVERFLOW_ACTIVE when drained or 90s deadline expires."""
        if self._state != SpotState.DRAINING_2MIN:
            return TransitionResult(
                previous_state=self._state,
                current_state=self._state,
                changed=False,
                reason="not_draining",
                instance_id=self.instance_id,
            )
        now = time.monotonic() if now_monotonic is None else now_monotonic
        if in_flight_requests <= 0:
            return self._transition(SpotState.OVERFLOW_ACTIVE, "drain_completed_zero_inflight")
        if self._drain_deadline_monotonic is not None and now >= self._drain_deadline_monotonic:
            return self._transition(SpotState.OVERFLOW_ACTIVE, "drain_timeout_expired")
        return TransitionResult(
            previous_state=self._state,
            current_state=self._state,
            changed=False,
            reason="still_draining",
            instance_id=self.instance_id,
        )

    def record_heartbeat(
        self,
        *,
        instance_id: str,
        in_flight_requests: int,
        ready: bool,
        now_monotonic: float | None = None,
    ) -> TransitionResult:
        """Process a verified 5s worker heartbeat; handles replacement READY switchback."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        self._last_heartbeat_monotonic = now
        self._in_flight_reported = max(0, in_flight_requests)

        if self._state == SpotState.DRAINING_2MIN and in_flight_requests <= 0:
            return self._transition(
                SpotState.OVERFLOW_ACTIVE,
                "heartbeat_confirmed_drain_zero",
                instance_id=instance_id,
            )

        if (
            self._state
            in (
                SpotState.OVERFLOW_ACTIVE,
                SpotState.BOOTING_REPLACEMENT,
                SpotState.HYDRATING_NEFF,
            )
            and ready
        ):
            return self._transition(
                SpotState.WARM_SPOT,
                "replacement_ready_switchback",
                instance_id=instance_id,
            )

        self.instance_id = instance_id
        return TransitionResult(
            previous_state=self._state,
            current_state=self._state,
            changed=False,
            reason="heartbeat_ok",
            instance_id=instance_id,
        )

    def check_heartbeat_timeout(self, now_monotonic: float | None = None) -> TransitionResult:
        """Auto-failover to OVERFLOW_ACTIVE if >= 3 consecutive heartbeats are missed."""
        if self._state not in (SpotState.WARM_SPOT, SpotState.DRAINING_2MIN):
            return TransitionResult(
                previous_state=self._state,
                current_state=self._state,
                changed=False,
                reason="heartbeat_timeout_not_applicable",
                instance_id=self.instance_id,
            )
        if self._last_heartbeat_monotonic is None:
            return TransitionResult(
                previous_state=self._state,
                current_state=self._state,
                changed=False,
                reason="no_heartbeat_baseline_yet",
                instance_id=self.instance_id,
            )
        now = time.monotonic() if now_monotonic is None else now_monotonic
        timeout_sec = float(self.heartbeat_interval_sec * self.missed_heartbeats_threshold)
        if (now - self._last_heartbeat_monotonic) >= timeout_sec:
            return self._transition(
                SpotState.OVERFLOW_ACTIVE,
                f"missed_{self.missed_heartbeats_threshold}_heartbeats",
            )
        return TransitionResult(
            previous_state=self._state,
            current_state=self._state,
            changed=False,
            reason="heartbeat_fresh",
            instance_id=self.instance_id,
        )

    def on_replacement_booting(self, replacement_instance_id: str) -> TransitionResult:
        """Transition OVERFLOW_ACTIVE -> BOOTING_REPLACEMENT."""
        if self._state != SpotState.OVERFLOW_ACTIVE:
            return TransitionResult(
                previous_state=self._state,
                current_state=self._state,
                changed=False,
                reason=f"cannot_boot_from_{self._state.value}",
                instance_id=replacement_instance_id,
            )
        return self._transition(
            SpotState.BOOTING_REPLACEMENT,
            "replacement_instance_launched",
            instance_id=replacement_instance_id,
        )

    def on_replacement_hydrating(self, replacement_instance_id: str) -> TransitionResult:
        """Transition BOOTING_REPLACEMENT (or OVERFLOW_ACTIVE) -> HYDRATING_NEFF."""
        if self._state not in (SpotState.BOOTING_REPLACEMENT, SpotState.OVERFLOW_ACTIVE):
            return TransitionResult(
                previous_state=self._state,
                current_state=self._state,
                changed=False,
                reason=f"cannot_hydrate_from_{self._state.value}",
                instance_id=replacement_instance_id,
            )
        return self._transition(
            SpotState.HYDRATING_NEFF,
            "hydrating_neff_and_weights",
            instance_id=replacement_instance_id,
        )

    def on_replacement_ready(self, replacement_instance_id: str) -> TransitionResult:
        """Complete Step 3 Switchback: transition HYDRATING_NEFF/BOOTING/OVERFLOW -> WARM_SPOT."""
        if self._state not in (
            SpotState.HYDRATING_NEFF,
            SpotState.BOOTING_REPLACEMENT,
            SpotState.OVERFLOW_ACTIVE,
        ):
            return TransitionResult(
                previous_state=self._state,
                current_state=self._state,
                changed=False,
                reason=f"already_in_{self._state.value}",
                instance_id=replacement_instance_id,
            )
        self._last_heartbeat_monotonic = time.monotonic()
        return self._transition(
            SpotState.WARM_SPOT,
            "replacement_ready_switchback",
            instance_id=replacement_instance_id,
        )

    def enter_simulation(self) -> TransitionResult:
        """Explicitly transition to SIMULATION mode for Gate-1 CPU runs."""
        return self._transition(SpotState.SIMULATION, "simulation_mode_enabled")
