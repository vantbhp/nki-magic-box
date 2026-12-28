// SPDX-License-Identifier: Apache-2.0
import type { ChipTelemetry, P2PLink, SliceAllocation } from "../../types/contracts";

interface ChipInspectorDrawerProps {
  chip: ChipTelemetry | null;
  slice: SliceAllocation | null;
  outboundLinks: P2PLink[];
  onClose: () => void;
}

function fmtNum(val: number | null, suffix: string, digits = 1): string {
  if (val === null) return "Chưa có dữ liệu";
  return `${val.toFixed(digits)}${suffix}`;
}

export function ChipInspectorDrawer({
  chip,
  slice,
  outboundLinks,
  onClose,
}: ChipInspectorDrawerProps) {
  if (!chip) return null;

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={`Chip c${chip.chip_id} Inspector`}
      onClick={onClose}
    >
      <aside className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="panel-header">
          <div className="panel-title-group">
            <h2 className="h2">
              Chip <span className="mono-tech">c{chip.chip_id}</span>{" "}
              <span className="mono-tech" style={{ color: "var(--text-secondary)" }}>
                ({chip.row},{chip.col})
              </span>
            </h2>
            <span className="caption">
              Pool: {chip.pool_id ?? "Unallocated"}
              {chip.stage_id !== null ? ` · Stage PP${chip.stage_id}` : ""}
            </span>
          </div>
          <button type="button" className="btn" onClick={onClose} aria-label="Close chip inspector">
            Close
          </button>
        </div>

        <div className="kpi-row">
          <div className="kpi-box">
            <span className="caption">HBM3e Used</span>
            <span className={chip.hbm_used_gib === null ? "kpi-value--unmeasured" : "kpi-value"}>
              {chip.hbm_used_gib === null
                ? "Chưa có dữ liệu"
                : `${chip.hbm_used_gib.toFixed(1)} / ${chip.hbm_total_gib.toFixed(0)} GiB`}
            </span>
          </div>
          <div className="kpi-box">
            <span className="caption">Die Temperature</span>
            <span className={chip.temp_celsius === null ? "kpi-value--unmeasured" : "kpi-value"}>
              {fmtNum(chip.temp_celsius, " °C")}
            </span>
          </div>
          <div className="kpi-box">
            <span className="caption">NeuronLink-v3 Errors</span>
            <span
              className={chip.neuronlink_errors === null ? "kpi-value--unmeasured" : "kpi-value"}
            >
              {chip.neuronlink_errors === null ? "Chưa có dữ liệu" : String(chip.neuronlink_errors)}
            </span>
          </div>
          <div className="kpi-box">
            <span className="caption">Kernel Engine</span>
            <span style={{ fontWeight: 600, fontSize: 13.5 }}>{chip.kernel_engine}</span>
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <span className="caption" style={{ fontWeight: 600 }}>
            Logical NeuronCores (LNC=2 · 4 LNCs / Chip)
          </span>
          <div className="lnc-grid">
            {chip.lnc_utilization_pct.map((util, idx) => {
              const lncId = chip.chip_id * 4 + idx;
              return (
                <div
                  key={lncId}
                  className={`lnc-cell ${util === null ? "lnc-cell--null" : ""}`}
                  style={{ height: 34, flexDirection: "column" }}
                >
                  {util !== null && (
                    <div
                      className="lnc-cell__fill"
                      style={{ height: `${Math.min(100, Math.max(0, util))}%` }}
                    />
                  )}
                  <span className="lnc-cell__label mono-tech" style={{ fontSize: 10.5 }}>
                    L{lncId}: {util === null ? "—" : `${util.toFixed(0)}%`}
                  </span>
                </div>
              );
            })}
          </div>
        </div>

        <div className="kpi-box">
          <span className="caption">Compiled .neff SHA-256 Prefix</span>
          <code style={{ fontSize: 12.5, color: "var(--text-primary)", wordBreak: "break-all" }}>
            {chip.neff_sha256_prefix ?? "Chưa có dữ liệu"}
          </code>
        </div>

        {slice && (
          <div className="kpi-box" style={{ gap: 6 }}>
            <span className="caption" style={{ fontWeight: 600 }}>
              Assigned Slice Allocation
            </span>
            <div style={{ fontSize: 13 }}>
              <strong>{slice.model_id}</strong>
            </div>
            <div className="caption">
              Slice: <span className="mono-tech">{slice.slice_id}</span> · Topology:{" "}
              <span className="mono-tech">
                TP={slice.tp_degree} × PP={slice.pp_degree} × DP={slice.dp_degree}
              </span>
            </div>
            <div className="caption">
              Transport: <span>{slice.pp_transport}</span> · Visible Cores:{" "}
              <span className="mono-tech">{slice.visible_cores_env}</span>
            </div>
          </div>
        )}

        <div className="kpi-box" style={{ gap: 6 }}>
          <span className="caption" style={{ fontWeight: 600 }}>
            Outbound 1-Hop Torus P2P Links ({outboundLinks.length})
          </span>
          {outboundLinks.length === 0 ? (
            <span className="caption">No outbound inter-stage P2P hops from this chip.</span>
          ) : (
            outboundLinks.map((lnk, idx) => (
              <div key={idx} className="caption mono-tech">
                c{lnk.src_chip.row * 4 + lnk.src_chip.col} ({lnk.src_chip.row},{lnk.src_chip.col}) →
                c{lnk.dst_chip.row * 4 + lnk.dst_chip.col} ({lnk.dst_chip.row},{lnk.dst_chip.col}) [
                {lnk.direction}, {lnk.torus_hops}-hop]
              </div>
            ))
          )}
        </div>
      </aside>
    </div>
  );
}
