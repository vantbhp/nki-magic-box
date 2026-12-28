// SPDX-License-Identifier: Apache-2.0
/**
 * NKI Magic Box Layer 3A Edge Proxy (Cloudflare Worker).
 *
 * Runs strictly outside AWS Spot instances. Enforces edge health probes, HMAC-SHA256
 * verification on internal Spot webhooks, X-NKI-* transparency headers, and structured
 * JSON observability logging before forwarding to the regional Control Plane origin.
 */

export interface Env {
  CONTROL_PLANE_ORIGIN: string;
  DEFAULT_REGION: string;
  NKI_BOX_WORKER_TOKEN?: string;
}

const MAX_TIMESTAMP_SKEW_SEC = 300;

function timingSafeEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) {
    return false;
  }
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a[i] ^ b[i];
  }
  return diff === 0;
}

function hexToBytes(hex: string): Uint8Array | null {
  if (hex.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(hex)) {
    return null;
  }
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i += 1) {
    bytes[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return bytes;
}

async function verifyWorkerWebhook(
  body: ArrayBuffer,
  timestampHeader: string | null,
  signatureHeader: string | null,
  secret: string
): Promise<{ ok: boolean; reason: string }> {
  if (!timestampHeader || !signatureHeader) {
    return { ok: false, reason: "missing_signature_headers" };
  }
  const ts = Number.parseInt(timestampHeader, 10);
  if (!Number.isFinite(ts)) {
    return { ok: false, reason: "malformed_timestamp" };
  }
  const nowSec = Math.floor(Date.now() / 1000);
  if (Math.abs(nowSec - ts) > MAX_TIMESTAMP_SKEW_SEC) {
    return { ok: false, reason: "timestamp_skew_exceeded" };
  }
  if (!signatureHeader.startsWith("sha256=")) {
    return { ok: false, reason: "unsupported_signature_prefix" };
  }
  const providedBytes = hexToBytes(signatureHeader.slice("sha256=".length));
  if (!providedBytes) {
    return { ok: false, reason: "invalid_signature_hex" };
  }

  const encoder = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    encoder.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const prefix = encoder.encode(`${ts}.`);
  const payloadBytes = new Uint8Array(body);
  const signingInput = new Uint8Array(prefix.length + payloadBytes.length);
  signingInput.set(prefix, 0);
  signingInput.set(payloadBytes, prefix.length);

  const computed = new Uint8Array(await crypto.subtle.sign("HMAC", key, signingInput));
  if (!timingSafeEqual(computed, providedBytes)) {
    return { ok: false, reason: "signature_mismatch" };
  }
  return { ok: true, reason: "verified" };
}

function logEvent(fields: Record<string, unknown>): void {
  console.log(
    JSON.stringify({
      service: "nki-magic-box-edge-cp",
      timestamp_utc: new Date().toISOString(),
      ...fields,
    })
  );
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const requestId = request.headers.get("X-Request-Id") ?? crypto.randomUUID();
    const startMs = Date.now();

    if (url.pathname === "/healthz") {
      return Response.json(
        {
          status: "ok",
          edge: "cloudflare-worker",
          region: env.DEFAULT_REGION,
        },
        {
          headers: {
            "X-NKI-Request-Id": requestId,
            "X-NKI-Backend": "edge-control-plane",
          },
        }
      );
    }

    let forwardBody: ArrayBuffer | null = null;
    if (url.pathname.startsWith("/internal/spot/")) {
      const secret = env.NKI_BOX_WORKER_TOKEN;
      if (!secret) {
        logEvent({ level: "error", request_id: requestId, event: "missing_worker_token_binding" });
        return Response.json({ error: "worker_token_unconfigured" }, { status: 503 });
      }
      forwardBody = await request.arrayBuffer();
      const check = await verifyWorkerWebhook(
        forwardBody,
        request.headers.get("X-NKI-Timestamp"),
        request.headers.get("X-NKI-Signature"),
        secret
      );
      if (!check.ok) {
        logEvent({
          level: "warn",
          request_id: requestId,
          path: url.pathname,
          event: "webhook_auth_rejected",
          reason: check.reason,
        });
        return Response.json({ error: check.reason }, { status: 401 });
      }
    }

    const upstreamUrl = new URL(url.pathname + url.search, env.CONTROL_PLANE_ORIGIN);
    const upstreamHeaders = new Headers(request.headers);
    upstreamHeaders.set("X-Request-Id", requestId);

    const init: RequestInit = {
      method: request.method,
      headers: upstreamHeaders,
      redirect: "manual",
    };
    if (request.method !== "GET" && request.method !== "HEAD") {
      init.body = forwardBody ?? request.body;
    }

    try {
      const upstreamResp = await fetch(upstreamUrl.toString(), init);
      const outHeaders = new Headers(upstreamResp.headers);
      if (!outHeaders.has("X-NKI-Request-Id")) {
        outHeaders.set("X-NKI-Request-Id", requestId);
      }

      logEvent({
        level: "info",
        request_id: requestId,
        method: request.method,
        path: url.pathname,
        status: upstreamResp.status,
        duration_ms: Date.now() - startMs,
        backend: outHeaders.get("X-NKI-Backend") ?? "unknown",
        spot_state: outHeaders.get("X-NKI-Spot-State") ?? "unknown",
      });

      return new Response(upstreamResp.body, {
        status: upstreamResp.status,
        statusText: upstreamResp.statusText,
        headers: outHeaders,
      });
    } catch (err) {
      logEvent({
        level: "error",
        request_id: requestId,
        path: url.pathname,
        event: "upstream_origin_unreachable",
        error: err instanceof Error ? err.message : String(err),
      });
      return Response.json(
        {
          error: {
            type: "control_plane_origin_unreachable",
            message: "Regional Control Plane origin is temporarily unreachable",
          },
        },
        {
          status: 503,
          headers: {
            "X-NKI-Request-Id": requestId,
            "X-NKI-Failover-Reason": "origin_unreachable",
          },
        }
      );
    }
  },
};
