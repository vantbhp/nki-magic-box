# SPDX-License-Identifier: Apache-2.0
"""5-Second HMAC-SHA256 Heartbeat Sender with Anti-Replay Timestamp."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
from pydantic import BaseModel

from nki_box.agent.spot_watcher import sign_webhook_payload
from nki_box.contracts.telemetry import SpotState


class HeartbeatPayload(BaseModel):
    """Signed heartbeat pushed from the Spot worker node to Layer 3A Control Plane."""

    instance_id: str
    spot_state: SpotState
    in_flight_requests: int = 0
    ready: bool = True
    drain_seconds_remaining: int | None = None
    timestamp_utc: str


def build_heartbeat(
    *,
    instance_id: str,
    spot_state: SpotState,
    in_flight_requests: int = 0,
    ready: bool = True,
    drain_seconds_remaining: int | None = None,
) -> HeartbeatPayload:
    return HeartbeatPayload(
        instance_id=instance_id,
        spot_state=spot_state,
        in_flight_requests=in_flight_requests,
        ready=ready,
        drain_seconds_remaining=drain_seconds_remaining,
        timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    )


class HeartbeatSender:
    """Periodic 5-second heartbeat publisher using anti-replay HMAC-SHA256 signatures."""

    def __init__(
        self,
        *,
        instance_id: str,
        control_plane_url: str,
        worker_token: str,
        interval_sec: float = 5.0,
        request_timeout_sec: float = 3.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.instance_id = instance_id
        self.control_plane_url = control_plane_url.rstrip("/")
        self._worker_token = worker_token
        self.interval_sec = interval_sec
        self.request_timeout_sec = request_timeout_sec
        self._http_client = http_client

    async def send_once(
        self,
        payload: HeartbeatPayload,
        *,
        timestamp_unix: int | None = None,
    ) -> httpx.Response:
        ts = timestamp_unix if timestamp_unix is not None else int(time.time())
        body = json.dumps(payload.model_dump(mode="json"), separators=(",", ":")).encode("utf-8")
        sig = sign_webhook_payload(body, ts, self._worker_token)
        headers = {
            "Content-Type": "application/json",
            "X-NKI-Timestamp": str(ts),
            "X-NKI-Signature": sig,
            "X-NKI-Instance-Id": self.instance_id,
        }
        url = f"{self.control_plane_url}/internal/spot/heartbeat"
        if self._http_client is not None:
            resp = await self._http_client.post(
                url,
                content=body,
                headers=headers,
                timeout=self.request_timeout_sec,
            )
        else:
            async with httpx.AsyncClient(timeout=self.request_timeout_sec) as client:
                resp = await client.post(url, content=body, headers=headers)
        resp.raise_for_status()
        return resp

    async def run_loop(
        self,
        stop_event: asyncio.Event,
        payload_factory: Callable[[], HeartbeatPayload],
    ) -> None:
        while not stop_event.is_set():
            with contextlib.suppress(httpx.HTTPError):
                await self.send_once(payload_factory())
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.interval_sec)
            except TimeoutError:
                continue
