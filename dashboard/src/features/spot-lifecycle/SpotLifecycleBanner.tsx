// SPDX-License-Identifier: Apache-2.0
import type { SpotState } from "../../types/contracts";

interface SpotLifecycleBannerProps {
  mode: "silicon" | "sim";
  spotState: SpotState;
  instanceId: string | null;
  drainSecondsRemaining: number | null;
  offlinePreviewActive: boolean;
}

const SPOT_FSM_STATES: { state: SpotState; label: string }[] = [
  { state: "WARM_SPOT", label: "Warm Spot" },
  { state: "DRAINING_2MIN", label: "Draining (2m ITN)" },
  { state: "OVERFLOW_ACTIVE", label: "Overflow Active" },
  { state: "BOOTING_REPLACEMENT", label: "Booting Replacement" },
  { state: "HYDRATING_NEFF", label: "Hydrating NEFF" },
  { state: "SIMULATION", label: "CPU Simulation" },
];

function pillClassForState(state: SpotState): string {
  switch (state) {
    case "WARM_SPOT":
      return "pill pill--spot";
    case "DRAINING_2MIN":
      return "pill pill--danger";
    case "OVERFLOW_ACTIVE":
      return "pill pill--overflow";
    case "BOOTING_REPLACEMENT":
    case "HYDRATING_NEFF":
      return "pill pill--copper";
    case "SIMULATION":
    default:
      return "pill pill--warn";
  }
}

function activeBorderForState(state: SpotState): string {
  switch (state) {
    case "WARM_SPOT":
      return "var(--status-spot)";
    case "DRAINING_2MIN":
      return "var(--status-danger)";
    case "OVERFLOW_ACTIVE":
      return "var(--status-overflow)";
    case "BOOTING_REPLACEMENT":
    case "HYDRATING_NEFF":
      return "var(--accent-copper)";
    case "SIMULATION":
    default:
      return "var(--status-warn)";
  }
}

export function SpotLifecycleBanner({
  mode,
  spotState,
  instanceId,
  drainSecondsRemaining,
  offlinePreviewActive,
}: SpotLifecycleBannerProps) {
  const isSimulation = mode === "sim" || spotState === "SIMULATION";

  return (
    <section className="col-12" aria-label="Spot Lifecycle and Execution Mode">
      {isSimulation && (
        <div
          className="sim-ribbon"
          role="status"
          aria-live="polite"
          data-testid="simulation-mode-banner"
          style={{ marginBottom: 10 }}
        >
          <span className="sim-ribbon__title">
            <span className="sim-dot" aria-hidden="true" />
            [SIMULATION / GATE-1 CPU DRY-RUN] · SIMULATION MODE — NO TRN2 SILICON
          </span>
          <span className="caption">
            {offlinePreviewActive
              ? "Offline schema preview (no live gateway connected). All hardware metrics remain null."
              : "CPU simulation backend active. Hardware utilization, thermals, and tok/s remain unmeasured."}
          </span>
        </div>
      )}

      <div className="panel spot-banner">
        <div className="spot-banner__top">
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <h2 className="h2">Spot Lifecycle FSM</h2>
            <span className={pillClassForState(spotState)}>{spotState}</span>
            {spotState === "DRAINING_2MIN" && (
              <span className="pill pill--danger">
                ITN Countdown:{" "}
                <span className="mono-tech">
                  {drainSecondsRemaining !== null ? `${drainSecondsRemaining}s` : "Not measured"}
                </span>
              </span>
            )}
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <span className="caption">
              Instance:{" "}
              <span className="mono-tech">{instanceId ?? "Not attached (CPU dry-run)"}</span>
            </span>
            <span className="caption">
              Mode: <strong style={{ color: "var(--text-primary)" }}>{mode.toUpperCase()}</strong>
            </span>
          </div>
        </div>

        <div className="spot-fsm-strip" role="list" aria-label="Spot FSM States">
          {SPOT_FSM_STATES.map((item) => {
            const active = item.state === spotState;
            return (
              <div
                key={item.state}
                role="listitem"
                aria-current={active ? "step" : undefined}
                className={`spot-fsm-node ${active ? "spot-fsm-node--active" : ""}`}
                style={
                  active
                    ? {
                        borderColor: activeBorderForState(item.state),
                        background: "var(--bg-elevated)",
                      }
                    : undefined
                }
              >
                {item.label}
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
