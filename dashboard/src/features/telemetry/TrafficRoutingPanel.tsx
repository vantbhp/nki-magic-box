// SPDX-License-Identifier: Apache-2.0
import type { TelemetryFrame } from "../../types/contracts";

interface TrafficRoutingPanelProps {
  frame: TelemetryFrame;
}

function fmtLatency(ms: number | null): string {
  if (ms === null) return "Chưa có dữ liệu";
  return `${ms.toFixed(1)} ms`;
}

export function TrafficRoutingPanel({ frame }: TrafficRoutingPanelProps) {
  const routes = Object.entries(frame.backend_request_counts);
  const totalRequests = routes.reduce((acc, [, count]) => acc + count, 0);

  return (
    <section className="panel col-6" aria-label="Traffic Latency and Backend Routing">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 className="h2">Gateway Latency &amp; Backend Routing</h2>
          <span className="caption">Dual-Protocol OpenAI + Anthropic unified IR stream</span>
        </div>
        <span className="pill">
          In-Flight: <span className="mono-tech">{frame.in_flight_requests}</span>
        </span>
      </div>

      <div className="kpi-row">
        <div className="kpi-box">
          <span className="caption">TTFT P50</span>
          <span className={frame.ttft_p50_ms === null ? "kpi-value--unmeasured" : "kpi-value"}>
            {fmtLatency(frame.ttft_p50_ms)}
          </span>
        </div>
        <div className="kpi-box">
          <span className="caption">TTFT P90</span>
          <span className={frame.ttft_p90_ms === null ? "kpi-value--unmeasured" : "kpi-value"}>
            {fmtLatency(frame.ttft_p90_ms)}
          </span>
        </div>
        <div className="kpi-box">
          <span className="caption">TPOT P50</span>
          <span className={frame.tpot_p50_ms === null ? "kpi-value--unmeasured" : "kpi-value"}>
            {fmtLatency(frame.tpot_p50_ms)}
          </span>
        </div>
      </div>

      <div className="kpi-box" style={{ gap: 8 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span className="caption" style={{ fontWeight: 600 }}>
            Backend Dispatch Counts
          </span>
          <span className="caption mono-tech">Total: {totalRequests}</span>
        </div>

        {routes.length === 0 ? (
          <span className="caption">Chưa có dữ liệu (no requests dispatched in current session).</span>
        ) : (
          routes.map(([backend, count]) => {
            const pct = totalRequests > 0 ? (count / totalRequests) * 100 : 0;
            const isOverflow = backend.toLowerCase().includes("overflow");
            return (
              <div key={backend} style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
                  <span>{backend}</span>
                  <span className="mono-tech">
                    {count} ({pct.toFixed(1)}%)
                  </span>
                </div>
                <div className="meter-track">
                  <div
                    className={`meter-fill ${
                      isOverflow ? "meter-fill--overflow" : "meter-fill--spot"
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })
        )}
      </div>
    </section>
  );
}
