// SPDX-License-Identifier: Apache-2.0
import type { HostHubTelemetry, HydrationProgress } from "../../types/contracts";

interface HostHubPanelProps {
  hostHub: HostHubTelemetry;
  hydration: HydrationProgress;
}

function fmtMs(val: number | null): string {
  if (val === null) return "Chưa có dữ liệu";
  return `${val.toFixed(1)} ms`;
}

export function HostHubPanel({ hostHub, hydration }: HostHubPanelProps) {
  const minMicro = Math.max(1, hostHub.configured_min_microbatches);
  const activeMicro = hostHub.active_microbatches;
  const microFillPct =
    activeMicro !== null ? Math.min(100, Math.round((activeMicro / minMicro) * 100)) : 0;

  const ddr5Tb = (hostHub.ddr5_total_gib / 1024).toFixed(0);
  const neffPct = hydration.neff_pct ?? 0;
  const weightsPct = hydration.weights_pct ?? 0;
  const totalWeightsGb = hydration.total_gib !== null ? `${hydration.total_gib.toFixed(0)} GB` : "626 GB";

  return (
    <section className="panel col-4" aria-label="Layer 3B Host CPU Hub">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 className="h2">Layer 3B · Host CPU Hub</h2>
          <span className="caption">
            <span className="mono-tech">
              {hostHub.vcpus_total} vCPU · {ddr5Tb} TB DDR5
            </span>
          </span>
        </div>
        <span className="pill pill--spot" data-testid="host-hub-hbm-badge">
          {hostHub.hbm_used_gib.toFixed(0)} GiB HBM3e Used
        </span>
      </div>

      {/* M >= 5 Micro-batch Pipeline Occupancy */}
      <div className="kpi-box" style={{ gap: 6 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span className="caption" style={{ fontWeight: 600 }}>
            Micro-Batch Occupancy (M &gt;= {minMicro})
          </span>
          <span className="mono-tech" style={{ fontSize: 12.5 }}>
            {activeMicro === null ? "Chưa có dữ liệu" : `${activeMicro} / ${minMicro}`}
          </span>
        </div>
        <div className="meter-track">
          <div
            className={`meter-fill ${
              activeMicro !== null && activeMicro >= minMicro ? "meter-fill--spot" : ""
            }`}
            style={{ width: `${microFillPct}%` }}
          />
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
          <span className="caption">
            Transport: <strong style={{ color: "var(--text-primary)" }}>{hostHub.interstage_transport}</strong>
          </span>
          <span className="caption">
            SHM Hop:{" "}
            <span className="mono-tech">
              {hostHub.shm_hop_latency_us === null
                ? "Chưa có dữ liệu"
                : `${hostHub.shm_hop_latency_us.toFixed(1)} µs`}
            </span>
          </span>
        </div>
        <div className="caption">
          Host DDR5 KV Offload:{" "}
          <span className="mono-tech">
            {hostHub.host_kv_offload_used_gib === null
              ? "Chưa có dữ liệu"
              : `${hostHub.host_kv_offload_used_gib.toFixed(1)} GiB`}
          </span>
        </div>
      </div>

      {/* CPU Plugin Latency Table */}
      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        <span className="caption" style={{ fontWeight: 600 }}>
          CPU Sidecar Plugins (Zero HBM Footprint)
        </span>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Plugin</th>
                <th>State</th>
                <th>P50 / P95</th>
                <th>Blocked</th>
              </tr>
            </thead>
            <tbody>
              {hostHub.plugins.length === 0 ? (
                <tr>
                  <td colSpan={4} className="caption">
                    Chưa có dữ liệu plugin.
                  </td>
                </tr>
              ) : (
                hostHub.plugins.map((plugin) => (
                  <tr key={plugin.name}>
                    <td style={{ fontWeight: 500 }}>{plugin.name}</td>
                    <td>
                      <span className={`pill ${plugin.enabled ? "pill--spot" : ""}`}>
                        {plugin.enabled ? "Enabled" : "Off"}
                      </span>
                    </td>
                    <td className="mono-tech" style={{ fontSize: 12 }}>
                      {plugin.p50_ms === null && plugin.p95_ms === null
                        ? "Chưa có dữ liệu"
                        : `${fmtMs(plugin.p50_ms)} / ${fmtMs(plugin.p95_ms)}`}
                    </td>
                    <td className="mono-tech" style={{ fontSize: 12 }}>
                      {plugin.requests_blocked}/{plugin.requests_checked}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Dual Hydration Bars: .neff + 626 GB Weights */}
      <div className="kpi-box" style={{ gap: 8 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span className="caption" style={{ fontWeight: 600 }}>
            S3 VPC Endpoint Hydration
          </span>
          <span className={`pill ${hydration.active ? "pill--copper" : ""}`}>
            {hydration.active ? "Hydrating" : "Standby"}
          </span>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
            <span>Compiled .neff Cache</span>
            <span className="mono-tech">
              {hydration.neff_pct === null ? "Chưa có dữ liệu" : `${hydration.neff_pct.toFixed(1)}%`}
            </span>
          </div>
          <div className="meter-track">
            <div className="meter-fill meter-fill--spot" style={{ width: `${neffPct}%` }} />
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
            <span>Model Weights ({totalWeightsGb})</span>
            <span className="mono-tech">
              {hydration.weights_pct === null
                ? "Chưa có dữ liệu"
                : `${hydration.weights_pct.toFixed(1)}%`}
            </span>
          </div>
          <div className="meter-track">
            <div className="meter-fill" style={{ width: `${weightsPct}%` }} />
          </div>
        </div>

        <div className="caption">
          Throughput:{" "}
          <span className="mono-tech">
            {hydration.measured_mib_s === null
              ? "Chưa có dữ liệu"
              : `${hydration.measured_mib_s.toFixed(0)} MiB/s`}
          </span>
          {hydration.hydrated_gib !== null && hydration.total_gib !== null && (
            <>
              {" "}
              ·{" "}
              <span className="mono-tech">
                {hydration.hydrated_gib.toFixed(1)} / {hydration.total_gib.toFixed(0)} GiB
              </span>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
