// SPDX-License-Identifier: Apache-2.0
import type { KernelEngine, SliceSummary } from "../../types/contracts";

interface SliceKernelTableProps {
  slices: SliceSummary[];
}

function enginePill(engine: KernelEngine): { label: string; className: string } {
  switch (engine) {
    case "nki-native":
      return { label: "NKI Native", className: "pill pill--spot" };
    case "nkilib":
      return { label: "nkilib", className: "pill pill--copper" };
    case "torchneuron-fallback":
      return { label: "Fallback", className: "pill pill--warn" };
    case "cpu-sim":
    default:
      return { label: "CPU Sim", className: "pill" };
  }
}

function poolPillClass(poolId: string): string {
  const lower = poolId.toLowerCase();
  if (lower.includes("pool-a") || lower.endsWith("_a")) return "pill pill--pool-a";
  if (lower.includes("pool-b") || lower.endsWith("_b")) return "pill pill--pool-b";
  if (lower.includes("pool-c") || lower.endsWith("_c")) return "pill pill--pool-c";
  return "pill";
}

export function SliceKernelTable({ slices }: SliceKernelTableProps) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div className="panel-header">
        <h2 className="h2">Active Slice &amp; Kernel Dispatch Audit</h2>
        <span className="caption">{slices.length} active slice(s)</span>
      </div>

      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>Pool</th>
              <th>Model / Slice</th>
              <th>Sharding</th>
              <th>Chips</th>
              <th>LNC Share</th>
              <th>Kernel Engine</th>
              <th>NKI / Fallback Ops</th>
            </tr>
          </thead>
          <tbody>
            {slices.length === 0 ? (
              <tr>
                <td colSpan={7} className="caption">
                  No slices allocated in active placement plan.
                </td>
              </tr>
            ) : (
              slices.map((s) => {
                const pill = enginePill(s.kernel_engine);
                return (
                  <tr key={s.slice_id}>
                    <td>
                      <span className={poolPillClass(s.pool_id)}>{s.pool_id}</span>
                    </td>
                    <td>
                      <div style={{ fontWeight: 500 }}>{s.model_id}</div>
                      <div className="caption mono-tech">{s.slice_id}</div>
                    </td>
                    <td className="mono-tech">
                      TP={s.tp} · PP={s.pp} · DP={s.dp}
                    </td>
                    <td className="mono-tech">{s.chips.length}</td>
                    <td className="mono-tech">{s.lnc_share_pct.toFixed(1)}%</td>
                    <td>
                      <span className={pill.className}>{pill.label}</span>
                    </td>
                    <td className="mono-tech">
                      {s.nki_ops} / {s.fallback_ops}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
