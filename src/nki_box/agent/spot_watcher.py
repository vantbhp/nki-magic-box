# SPDX-License-Identifier: Apache-2.0
"""IMDSv2 Spot Rebalance & 2-Minute Interruption Watcher with HMAC-SHA256 Webhook Push."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Literal

import httpx
from pydantic import BaseModel


def sign_webhook_payload(payload_bytes: bytes, timestamp_unix: int, secret: str) -> str:
    """Compute anti-replay HMAC-SHA256 signature over ``<timestamp>.<payload>``."""
    signing_input = f"{timestamp_unix}.".encode() + payload_bytes
    digest = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class SpotSignal(BaseModel):
    """Normalized IMDSv2 Spot interruption or rebalance signal pushed to Control Plane."""

    signal_type: Literal["rebalance_recommendation", "spot_termination"]
    instance_id: str
    action: str | None = None
    termination_time_iso: str | None = None
    detected_at_utc: str


class SpotWatcher:
    """Polls AWS EC2 IMDSv2 for Spot rebalance/termination notices and pushes signed webhooks.

    ``imds_base_url`` and ``http_client`` are injectable for deterministic Gate 1 & Gate 3
    local chaos testing without AWS network dependencies.
    """

    def __init__(
        self,
        *,
        instance_id: str,
        control_plane_url: str,
        worker_token: str,
        imds_base_url: str = "http://169.254.169.254",
        poll_interval_sec: float = 2.0,
        request_timeout_sec: float = 2.0,
        imds_client: httpx.AsyncClient | None = None,
        control_plane_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.instance_id = instance_id
        self.control_plane_url = control_plane_url.rstrip("/")
        self._worker_token = worker_token
        self.imds_base_url = imds_base_url.rstrip("/")
        self.poll_interval_sec = poll_interval_sec
        self.request_timeout_sec = request_timeout_sec
        self._imds_client = imds_client
        self._cp_client = control_plane_client
        self._cached_token: str | None = None
        self._token_expires_monotonic: float = 0.0
        self._emitted_signals: set[tuple[str, str | None]] = set()

    async def fetch_imdsv2_token(self, ttl_seconds: int = 21600) -> str:
        """Fetch an IMDSv2 session token via PUT /latest/api/token."""
        now = time.monotonic()
        if self._cached_token is not None and now < self._token_expires_monotonic:
            return self._cached_token

        url = f"{self.imds_base_url}/latest/api/token"
        headers = {"X-aws-ec2-metadata-token-ttl-seconds": str(ttl_seconds)}
        if self._imds_client is not None:
            resp = await self._imds_client.put(url, headers=headers, timeout=self.request_timeout_sec)
        else:
            async with httpx.AsyncClient(timeout=self.request_timeout_sec) as client:
                resp = await client.put(url, headers=headers)
        resp.raise_for_status()
        token = resp.text.strip()
        self._cached_token = token
        self._token_expires_monotonic = now + max(60.0, float(ttl_seconds) - 120.0)
        return token

    async def _imds_get(self, path: str, token: str) -> httpx.Response:
        url = f"{self.imds_base_url}{path}"
        headers = {"X-aws-ec2-metadata-token": token}
        if self._imds_client is not None:
            return await self._imds_client.get(url, headers=headers, timeout=self.request_timeout_sec)
        async with httpx.AsyncClient(timeout=self.request_timeout_sec) as client:
            return await client.get(url, headers=headers)

    async def poll_once(self) -> list[SpotSignal]:
        """Poll IMDSv2 rebalance recommendation and 2-min Spot termination endpoints."""
        token = await self.fetch_imdsv2_token()
        now_utc = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        signals: list[SpotSignal] = []

        # 1. Check Spot 2-minute interruption notice (/latest/meta-data/spot/instance-action)
        action_resp = await self._imds_get("/latest/meta-data/spot/instance-action", token)
        if action_resp.status_code == 200 and action_resp.text.strip():
            data = action_resp.json()
            term_time = str(data.get("time")) if data.get("time") is not None else None
            action = str(data.get("action")) if data.get("action") is not None else "terminate"
            key = ("spot_termination", term_time)
            if key not in self._emitted_signals:
                self._emitted_signals.add(key)
                signals.append(
                    SpotSignal(
                        signal_type="spot_termination",
                        instance_id=self.instance_id,
                        action=action,
                        termination_time_iso=term_time,
                        detected_at_utc=now_utc,
                    )
                )

        # 2. Check EC2 rebalance recommendation (/latest/meta-data/events/recommendations/rebalance)
        rebal_resp = await self._imds_get("/latest/meta-data/events/recommendations/rebalance", token)
        if rebal_resp.status_code == 200 and rebal_resp.text.strip():
            data = rebal_resp.json()
            notice_time = (
                str(data.get("noticeTime")) if data.get("noticeTime") is not None else None
            )
            key = ("rebalance_recommendation", notice_time)
            if key not in self._emitted_signals:
                self._emitted_signals.add(key)
                signals.append(
                    SpotSignal(
                        signal_type="rebalance_recommendation",
                        instance_id=self.instance_id,
                        action="rebalance",
                        termination_time_iso=notice_time,
                        detected_at_utc=now_utc,
                    )
                )

        return signals

    async def push_signal(
        self,
        signal: SpotSignal,
        *,
        timestamp_unix: int | None = None,
    ) -> httpx.Response:
        """Sign and push a SpotSignal to Layer 3A Control Plane via HMAC-SHA256 webhook."""
        ts = timestamp_unix if timestamp_unix is not None else int(time.time())
        payload_bytes = json.dumps(signal.model_dump(mode="json"), separators=(",", ":")).encode(
            "utf-8"
        )
        signature = sign_webhook_payload(payload_bytes, ts, self._worker_token)
        headers = {
            "Content-Type": "application/json",
            "X-NKI-Timestamp": str(ts),
            "X-NKI-Signature": signature,
            "X-NKI-Instance-Id": self.instance_id,
        }
        url = f"{self.control_plane_url}/internal/spot/signal"
        if self._cp_client is not None:
            resp = await self._cp_client.post(
                url,
                content=payload_bytes,
                headers=headers,
                timeout=self.request_timeout_sec,
            )
        else:
            async with httpx.AsyncClient(timeout=self.request_timeout_sec) as client:
                resp = await client.post(url, content=payload_bytes, headers=headers)
        resp.raise_for_status()
        return resp

    async def run_loop(
        self,
        stop_event: asyncio.Event,
        *,
        on_signal: Callable[[SpotSignal], Awaitable[None]] | None = None,
    ) -> None:
        """Continuously poll IMDSv2 and push verified signals until ``stop_event`` is set."""
        while not stop_event.is_set():
            try:
                signals = await self.poll_once()
                for sig in signals:
                    await self.push_signal(sig)
                    if on_signal is not None:
                        await on_signal(sig)
            except httpx.HTTPError:
                pass
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.poll_interval_sec)
            except TimeoutError:
                continue
