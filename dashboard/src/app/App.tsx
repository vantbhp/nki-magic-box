// SPDX-License-Identifier: Apache-2.0
import { useEffect, useState, useSyncExternalStore } from "react";
import { CacheAndEventTimeline } from "../features/cache-events/CacheAndEventTimeline";
import { EconomicsPanel } from "../features/economics/EconomicsPanel";
import { HostHubPanel } from "../features/host-hub/HostHubPanel";
import { SpotLifecycleBanner } from "../features/spot-lifecycle/SpotLifecycleBanner";
import { TrafficRoutingPanel } from "../features/telemetry/TrafficRoutingPanel";
import { TorusHeatmap } from "../features/torus/TorusHeatmap";
import {
  telemetryStore,
  type OfflinePreviewMode,
} from "../services/telemetryStore";

type ThemeMode = "dark" | "light";

export function App() {
  const snapshot = useSyncExternalStore(
    telemetryStore.subscribe,
    telemetryStore.getSnapshot
  );

  const [theme, setTheme] = useState<ThemeMode>("dark");

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  };

  const handlePreviewChange = (mode: OfflinePreviewMode) => {
    telemetryStore.setOfflinePreview(mode);
  };

  const connPillClass =
    snapshot.connectionStatus === "connected"
      ? "pill pill--spot"
      : snapshot.connectionStatus === "reconnecting"
        ? "pill pill--warn"
        : snapshot.connectionStatus === "offline"
          ? "pill pill--danger"
          : "pill";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-brand">
          <div className="brand-mark" aria-hidden="true">
            NKI
          </div>
          <div style={{ minWidth: 0 }}>
            <h1 className="h1">NKI Magic Box</h1>
            <div className="caption">
              Precision Silicon Instrument ·{" "}
              <span className="mono-tech">
                {snapshot.topology?.instance_type ?? "trn2.48xlarge"}
              </span>
            </div>
          </div>
        </div>

        <div className="topbar-controls">
          <span className={connPillClass}>
            {snapshot.connectionStatus === "connected"
              ? "Live Telemetry"
              : snapshot.connectionStatus === "reconnecting"
                ? `Reconnecting (#${snapshot.wsReconnectAttempt})`
                : snapshot.connectionStatus === "connecting"
                  ? "Connecting"
                  : "Offline"}
          </span>

          <span className="pill">State: {snapshot.uiState}</span>

          {/* Interactive view-state switcher shown ONLY when standalone offline without a live backend */}
          {!snapshot.liveBackendAvailable && (
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span className="caption">Offline Preview:</span>
              <select
                aria-label="Offline schema preview state"
                className="select-control"
                value={snapshot.offlinePreview}
                onChange={(e) => handlePreviewChange(e.target.value as OfflinePreviewMode)}
              >
                <option value="none">Error / Degraded (Live Fetch Failed)</option>
                <option value="loading">Loading Skeleton</option>
                <option value="sim_10_4_2">CPU Sim · Canonical 10+4+2</option>
                <option value="sim_tp64">CPU Sim · Flagship TP=64</option>
                <option value="sim_16x1">CPU Sim · 16×1 DP</option>
              </select>
            </label>
          )}

          <button type="button" className="btn" onClick={toggleTheme}>
            {theme === "dark" ? "Alabaster Lab (Light)" : "Graphite Ceramic (Dark)"}
          </button>
        </div>
      </header>

      {/* UI STATE 1: LOADING */}
      {snapshot.uiState === "loading" && (
        <main className="bento-grid" aria-busy="true" data-testid="state-loading">
          <div className="state-card col-12">
            <h2 className="h2">Connecting to NKI Magic Box Gateway (/v1/topology)…</h2>
            <div className="skeleton-block" style={{ width: "65%" }} />
            <div className="skeleton-block" style={{ width: "92%", height: 110 }} />
            <div className="skeleton-block" style={{ width: "78%" }} />
          </div>
        </main>
      )}

      {/* UI STATE 2: ERROR / DEGRADED */}
      {snapshot.uiState === "error" && (
        <main className="bento-grid" data-testid="state-error">
          <div
            className="sim-ribbon col-12"
            role="status"
            data-testid="simulation-mode-banner"
          >
            <span className="sim-ribbon__title">
              <span className="sim-dot" aria-hidden="true" />
              [SIMULATION / GATE-1 CPU DRY-RUN] · SIMULATION MODE — NO TRN2 SILICON
            </span>
            <span className="caption">
              No live gateway telemetry reachable; hardware metrics cannot be measured.
            </span>
          </div>

          <section className="state-card col-12" role="alert">
            <div className="panel-header">
              <h2 className="h2">Gateway Telemetry Unavailable (Degraded State)</h2>
              <span className="pill pill--danger">HTTP / WS Offline</span>
            </div>
            <p style={{ margin: 0, color: "var(--text-secondary)" }}>
              Could not reach <code>GET /v1/topology</code>. Verify the local NKI Magic Box gateway
              is running, or inspect the deterministic CPU Simulation topology schema below (all
              silicon telemetry values remain strictly null).
            </p>
            {snapshot.errorMessage && (
              <pre
                style={{
                  margin: 0,
                  padding: "10px 12px",
                  borderRadius: 6,
                  background: "var(--bg-inset)",
                  border: "1px solid var(--border-hairline)",
                  fontSize: 12,
                  overflowX: "auto",
                }}
              >
                {snapshot.errorMessage}
              </pre>
            )}
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              <button
                type="button"
                className="btn btn--primary"
                onClick={() => void telemetryStore.connectLive()}
              >
                Retry Live Connection
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => handlePreviewChange("sim_10_4_2")}
              >
                Inspect CPU Sim 10+4+2 Schema
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => handlePreviewChange("sim_tp64")}
              >
                Inspect CPU Sim TP=64 Schema
              </button>
            </div>
          </section>
        </main>
      )}

      {/* UI STATE 3 (EMPTY / CPU SIM) & UI STATE 4 (POPULATED SILICON) */}
      {(snapshot.uiState === "empty_sim" || snapshot.uiState === "populated") &&
        snapshot.topology &&
        snapshot.frame && (
          <main
            className="bento-grid"
            data-testid={
              snapshot.uiState === "populated" ? "state-populated" : "state-empty-sim"
            }
          >
            <SpotLifecycleBanner
              mode={snapshot.frame.mode}
              spotState={snapshot.frame.spot_state}
              instanceId={snapshot.frame.instance_id}
              drainSecondsRemaining={snapshot.frame.drain_seconds_remaining}
              offlinePreviewActive={!snapshot.liveBackendAvailable}
            />

            <TorusHeatmap
              plan={snapshot.topology.plan}
              slices={snapshot.topology.slices}
              chips={snapshot.frame.chips}
              activeTransport={snapshot.frame.host_hub.interstage_transport}
              activeMailboxBucket={snapshot.frame.host_hub.active_mailbox_bucket}
            />

            <HostHubPanel
              hostHub={snapshot.frame.host_hub}
              hydration={snapshot.frame.hydration}
            />

            <EconomicsPanel economics={snapshot.frame.economics} />

            <TrafficRoutingPanel frame={snapshot.frame} />

            <CacheAndEventTimeline
              plan={snapshot.topology.plan}
              recentEvents={snapshot.frame.recent_events}
            />
          </main>
        )}
    </div>
  );
}
