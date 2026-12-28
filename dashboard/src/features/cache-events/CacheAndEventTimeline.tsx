// SPDX-License-Identifier: Apache-2.0
import type { PlacementPlan } from "../../types/contracts";

interface CacheAndEventTimelineProps {
  plan: PlacementPlan;
  recentEvents: Record<string, string>[];
}

export function CacheAndEventTimeline({ plan, recentEvents }: CacheAndEventTimelineProps) {
  const invariants = Object.entries(plan.invariants_verified);

  return (
    <section className="panel col-12" aria-label="Placement Invariants and Event Timeline">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 className="h2">Placement Invariants &amp; Control-Plane Event Log</h2>
          <span className="caption">
            Plan ID: <span className="mono-tech">{plan.plan_id}</span> · Hardware:{" "}
            <span className="mono-tech">{plan.hardware_profile}</span>
          </span>
        </div>
        <span className="caption">
          Unallocated LNC Ratio:{" "}
          <span className="mono-tech">{(plan.unallocated_lnc_ratio * 100).toFixed(1)}%</span>
        </span>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
        {invariants.map(([name, ok]) => (
          <span key={name} className={`pill ${ok ? "pill--spot" : "pill--danger"}`}>
            {ok ? "PASS" : "FAIL"} · {name}
          </span>
        ))}
      </div>

      {plan.notes.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
          {plan.notes.map((note, idx) => (
            <div key={idx} className="caption">
              • {note}
            </div>
          ))}
        </div>
      )}

      <ul className="event-list" aria-label="Recent Control Plane Events">
        {recentEvents.length === 0 ? (
          <li className="event-item">
            <span className="caption">No telemetry or lifecycle events recorded yet.</span>
          </li>
        ) : (
          recentEvents.slice(0, 10).map((ev, idx) => (
            <li key={idx} className="event-item">
              <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
                <span className="mono-tech caption">
                  {ev.timestamp ?? ev.timestamp_utc ?? "—"}
                </span>
                {(ev.code ?? ev.event) && (
                  <code style={{ fontSize: 11.5 }}>{ev.code ?? ev.event}</code>
                )}
                {ev.level && (
                  <span
                    className={`pill ${
                      ev.level === "error"
                        ? "pill--danger"
                        : ev.level === "warn"
                          ? "pill--warn"
                          : ""
                    }`}
                  >
                    {ev.level}
                  </span>
                )}
              </div>
              <span style={{ fontSize: 13 }}>
                {ev.message ?? ev.detail ?? JSON.stringify(ev)}
              </span>
            </li>
          ))
        )}
      </ul>
    </section>
  );
}
