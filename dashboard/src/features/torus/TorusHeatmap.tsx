// SPDX-License-Identifier: Apache-2.0
import { useMemo, useState } from "react";
import type {
  ChipTelemetry,
  P2PLink,
  PlacementPlan,
  PPTransportKind,
  SliceAllocation,
  SliceSummary,
  StaticMailboxBucket,
} from "../../types/contracts";
import { ChipInspectorDrawer } from "./ChipInspectorDrawer";
import { SliceKernelTable } from "./SliceKernelTable";

interface TorusHeatmapProps {
  plan: PlacementPlan;
  slices: SliceSummary[];
  chips: ChipTelemetry[];
  activeTransport: PPTransportKind;
  activeMailboxBucket: StaticMailboxBucket | null;
}

function poolCardClass(poolId: string | null): string {
  if (!poolId) return "chip-card--free";
  const lower = poolId.toLowerCase();
  if (lower.includes("pool-a") || lower.endsWith("_a")) return "chip-card--pool-a";
  if (lower.includes("pool-b") || lower.endsWith("_b")) return "chip-card--pool-b";
  if (lower.includes("pool-c") || lower.endsWith("_c")) return "chip-card--pool-c";
  return "chip-card--pool-a";
}

function cellCenterPercent(row: number, col: number): { x: number; y: number } {
  return {
    x: col * 25 + 12.5,
    y: row * 25 + 12.5,
  };
}

export function TorusHeatmap({
  plan,
  slices,
  chips,
  activeTransport,
  activeMailboxBucket,
}: TorusHeatmapProps) {
  const [selectedChipId, setSelectedChipId] = useState<number | null>(null);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [overlayModeOverride, setOverlayModeOverride] = useState<PPTransportKind | null>(null);

  const effectiveTransport: PPTransportKind =
    overlayModeOverride ??
    (activeTransport !== "none"
      ? activeTransport
      : plan.slices.find((s) => s.pp_degree > 1)?.pp_transport ?? "none");

  const chipMap = useMemo(() => {
    const map = new Map<number, ChipTelemetry>();
    for (const c of chips) {
      map.set(c.chip_id, c);
    }
    return map;
  }, [chips]);

  const chipSliceMap = useMemo(() => {
    const map = new Map<number, { slice: SliceAllocation; stageId: number | null }>();
    for (const slice of plan.slices) {
      for (const stage of slice.stages) {
        for (const coord of stage.chips) {
          map.set(coord.row * 4 + coord.col, {
            slice,
            stageId: slice.pp_degree > 1 ? stage.stage_id : null,
          });
        }
      }
    }
    return map;
  }, [plan]);

  const allP2pLinks = useMemo(() => {
    const links: P2PLink[] = [];
    for (const slice of plan.slices) {
      for (const stage of slice.stages) {
        for (const lnk of stage.outbound_p2p) {
          links.push(lnk);
        }
      }
    }
    return links;
  }, [plan]);

  const hasWrapLink = allP2pLinks.some((l) => l.direction.startsWith("wrap_"));

  const orderedChips: ChipTelemetry[] = useMemo(() => {
    const list: ChipTelemetry[] = [];
    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 4; col++) {
        const id = row * 4 + col;
        const existing = chipMap.get(id);
        if (existing) {
          list.push(existing);
        } else {
          const assignment = chipSliceMap.get(id);
          list.push({
            chip_id: id,
            row,
            col,
            pool_id: assignment?.slice.pool_id ?? null,
            stage_id: assignment?.stageId ?? null,
            lnc_utilization_pct: [null, null, null, null],
            hbm_used_gib: null,
            hbm_total_gib: 96.0,
            temp_celsius: null,
            neuronlink_errors: null,
            kernel_engine: "cpu-sim",
            neff_sha256_prefix: null,
          });
        }
      }
    }
    return list;
  }, [chipMap, chipSliceMap]);

  const selectedChip =
    selectedChipId !== null ? orderedChips.find((c) => c.chip_id === selectedChipId) ?? null : null;
  const selectedSlice =
    selectedChipId !== null ? chipSliceMap.get(selectedChipId)?.slice ?? null : null;
  const selectedChipLinks =
    selectedChipId !== null
      ? allP2pLinks.filter(
          (l) => l.src_chip.row * 4 + l.src_chip.col === selectedChipId
        )
      : [];

  return (
    <section className="panel col-8" aria-label="4x4 2D Torus 16-Chip Heatmap">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 className="h2">4×4 2D Torus Fabric · 16 Trainium2 Chips (64 LNCs)</h2>
          <span className="caption">
            Preset: <strong style={{ color: "var(--text-primary)" }}>{plan.preset}</strong> ·
            LNC={plan.lnc_config} · Click any chip to inspect LNCs, HBM3e &amp; .neff digest
          </span>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center" }}>
          <button
            type="button"
            className={`btn ${showOverlay ? "btn--active" : ""}`}
            onClick={() => setShowOverlay((v) => !v)}
          >
            {showOverlay ? "Hide Snake PP Overlay" : "Show Snake PP Overlay"}
          </button>
          {allP2pLinks.length > 0 && (
            <button
              type="button"
              className="btn"
              onClick={() =>
                setOverlayModeOverride((prev) => {
                  const cur = prev ?? effectiveTransport;
                  return cur === "posix_shm_stage_workers"
                    ? "nki_comm_static_mailbox"
                    : "posix_shm_stage_workers";
                })
              }
            >
              {effectiveTransport === "nki_comm_static_mailbox"
                ? "Phase 2: nki_comm (Solid)"
                : "Phase 1: POSIX SHM (Dashed)"}
            </button>
          )}
        </div>
      </div>

      {/* Pool Legend & Transport Indicator */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
        <span className="pill pill--pool-b">Pool B · Patina Teal (Row 0)</span>
        <span className="pill pill--pool-a">Pool A · Kiln Copper (Rows 1–3 Snake)</span>
        <span className="pill pill--pool-c">Pool C · Mineral Slate (Row 1 East)</span>
        {hasWrapLink && (
          <span className="pill pill--copper">
            Torus 1-Hop Wrap: <span className="mono-tech">c12→c15</span>
          </span>
        )}
        {effectiveTransport === "nki_comm_static_mailbox" && (
          <span className="pill pill--spot">
            Mailboxes:{" "}
            <span className="mono-tech">
              {activeMailboxBucket ? `${activeMailboxBucket} active` : "1MB / 8MB / 32MB"}
            </span>
          </span>
        )}
      </div>

      <div className="torus-wrapper">
        <div className="torus-grid" data-testid="torus-grid">
          {orderedChips.map((chip) => {
            const hbmPct =
              chip.hbm_used_gib !== null && chip.hbm_total_gib > 0
                ? Math.min(100, (chip.hbm_used_gib / chip.hbm_total_gib) * 100)
                : 0;
            const isSelected = selectedChipId === chip.chip_id;
            return (
              <button
                key={chip.chip_id}
                type="button"
                data-testid={`torus-chip-${chip.chip_id}`}
                className={`chip-card ${poolCardClass(chip.pool_id)} ${
                  isSelected ? "chip-card--selected" : ""
                }`}
                onClick={() => setSelectedChipId(chip.chip_id)}
              >
                <div className="chip-card__head">
                  <span className="chip-coord mono-tech">
                    c{chip.chip_id} ({chip.row},{chip.col})
                  </span>
                  <div className="chip-tags">
                    {chip.stage_id !== null && (
                      <span className="chip-tag chip-tag--stage">PP{chip.stage_id}</span>
                    )}
                    <span className="chip-tag">{chip.pool_id ?? "free"}</span>
                  </div>
                </div>

                {/* 4 LNC mini-cells */}
                <div className="lnc-grid" aria-label={`Chip ${chip.chip_id} LNCs`}>
                  {chip.lnc_utilization_pct.map((u, idx) => (
                    <div
                      key={idx}
                      className={`lnc-cell ${u === null ? "lnc-cell--null" : ""}`}
                      title={
                        u === null
                          ? `LNC ${chip.chip_id * 4 + idx}: Unmeasured`
                          : `LNC ${chip.chip_id * 4 + idx}: ${u.toFixed(1)}%`
                      }
                    >
                      {u !== null && (
                        <div
                          className="lnc-cell__fill"
                          style={{ height: `${Math.min(100, Math.max(0, u))}%` }}
                        />
                      )}
                      <span className="lnc-cell__label mono-tech">
                        {u === null ? "—" : `${Math.round(u)}`}
                      </span>
                    </div>
                  ))}
                </div>

                {/* HBM3e bar */}
                <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: 11,
                      color: "var(--text-secondary)",
                    }}
                  >
                    <span>HBM3e</span>
                    <span className="mono-tech">
                      {chip.hbm_used_gib === null
                        ? `— / ${chip.hbm_total_gib.toFixed(0)} GiB`
                        : `${chip.hbm_used_gib.toFixed(1)} / ${chip.hbm_total_gib.toFixed(0)} GiB`}
                    </span>
                  </div>
                  <div className="meter-track">
                    <div className="meter-fill" style={{ width: `${hbmPct}%` }} />
                  </div>
                </div>
              </button>
            );
          })}
        </div>

        {/* SVG Snake PP Overlay (Dashed = Phase 1 POSIX SHM, Solid Arrows = Phase 2 nki_comm) */}
        {showOverlay && allP2pLinks.length > 0 && (
          <svg
            className="torus-overlay-svg"
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            <defs>
              <marker
                id="pp-arrow-copper"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="4.5"
                markerHeight="4.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent-copper)" />
              </marker>
            </defs>
            {allP2pLinks.map((lnk, idx) => {
              const p1 = cellCenterPercent(lnk.src_chip.row, lnk.src_chip.col);
              const p2 = cellCenterPercent(lnk.dst_chip.row, lnk.dst_chip.col);
              const isSolid = effectiveTransport === "nki_comm_static_mailbox";
              const isWrap = lnk.direction.startsWith("wrap_");
              if (isWrap) {
                const ctrlY = Math.min(99, p1.y + 11);
                return (
                  <path
                    key={idx}
                    d={`M ${p1.x} ${p1.y} Q 50 ${ctrlY} ${p2.x} ${p2.y}`}
                    fill="none"
                    stroke="var(--accent-copper)"
                    strokeWidth="0.65"
                    strokeDasharray={isSolid ? undefined : "2.2 1.6"}
                    markerEnd={isSolid ? "url(#pp-arrow-copper)" : undefined}
                    opacity="0.92"
                  />
                );
              }
              return (
                <line
                  key={idx}
                  x1={p1.x}
                  y1={p1.y}
                  x2={p2.x}
                  y2={p2.y}
                  stroke="var(--accent-copper)"
                  strokeWidth="0.65"
                  strokeDasharray={isSolid ? undefined : "2.2 1.6"}
                  markerEnd={isSolid ? "url(#pp-arrow-copper)" : undefined}
                  opacity="0.9"
                />
              );
            })}
          </svg>
        )}
      </div>

      <SliceKernelTable slices={slices} />

      <ChipInspectorDrawer
        chip={selectedChip}
        slice={selectedSlice}
        outboundLinks={selectedChipLinks}
        onClose={() => setSelectedChipId(null)}
      />
    </section>
  );
}
