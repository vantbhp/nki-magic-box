// SPDX-License-Identifier: Apache-2.0
import type { EconomicsSnapshot } from "../../types/contracts";

interface EconomicsPanelProps {
  economics: EconomicsSnapshot;
}

export function EconomicsPanel({ economics }: EconomicsPanelProps) {
  const poolEntries = Object.entries(economics.pool_hourly_shares_usd);
  const totalPoolHourly = poolEntries.reduce((acc, [, v]) => acc + v, 0);
  const overflowCap = Math.max(0.01, economics.overflow_cap_per_min_usd);
  const overflowPct = Math.min(100, (economics.overflow_spend_last_min_usd / overflowCap) * 100);

  return (
    <section className="panel col-6" aria-label="Spot Economics and Overflow Budget">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 className="h2">Live Spot Economics &amp; Unit Metering</h2>
          <span className="caption">
            AZ:{" "}
            <span className="mono-tech">
              {economics.availability_zone ?? "Unconfigured (CPU dry-run)"}
            </span>
          </span>
        </div>
        <span className="pill pill--copper">Rule-0 Metered</span>
      </div>

      <div className="kpi-row">
        <div className="kpi-box">
          <span className="caption">Live Spot Rate</span>
          <span
            className={
              economics.spot_hourly_rate_usd === null ? "kpi-value--unmeasured" : "kpi-value"
            }
          >
            {economics.spot_hourly_rate_usd === null
              ? "Unconfigured"
              : `$${economics.spot_hourly_rate_usd.toFixed(2)}/h`}
          </span>
        </div>

        <div className="kpi-box">
          <span className="caption">Measured Throughput</span>
          <span
            className={
              economics.measured_tok_s_total === null ? "kpi-value--unmeasured" : "kpi-value"
            }
          >
            {economics.measured_tok_s_total === null
              ? "Not measured (Gate 2)"
              : `${economics.measured_tok_s_total.toFixed(1)} tok/s`}
          </span>
          {economics.measured_tok_s_output !== null && (
            <span className="caption mono-tech">
              Output: {economics.measured_tok_s_output.toFixed(1)} tok/s
            </span>
          )}
        </div>

        <div className="kpi-box">
          <span className="caption">Effective $/1M Output Tok</span>
          <span
            className={
              economics.effective_usd_per_1m_output === null ? "kpi-value--unmeasured" : "kpi-value"
            }
          >
            {economics.effective_usd_per_1m_output === null
              ? "Not measured (Gate 2)"
              : `$${economics.effective_usd_per_1m_output.toFixed(3)}`}
          </span>
          {economics.effective_usd_per_1m_total !== null && (
            <span className="caption mono-tech">
              Total: ${economics.effective_usd_per_1m_total.toFixed(3)}/1M
            </span>
          )}
        </div>
      </div>

      {/* Pool A / B / C Hourly Cost Breakdown */}
      <div className="kpi-box" style={{ gap: 8 }}>
        <span className="caption" style={{ fontWeight: 600 }}>
          Pool Hourly Cost Share Breakdown (LNC Ratio)
        </span>
        {poolEntries.length === 0 ? (
          <span className="caption">
            Unconfigured (awaiting live EC2 Spot hourly rate from control plane).
          </span>
        ) : (
          poolEntries.map(([poolId, usdPerHr]) => {
            const sharePct = totalPoolHourly > 0 ? (usdPerHr / totalPoolHourly) * 100 : 0;
            const fillClass = poolId.toLowerCase().includes("pool-b")
              ? "meter-fill--pool-b"
              : poolId.toLowerCase().includes("pool-c")
                ? "meter-fill--pool-c"
                : "";
            return (
              <div key={poolId} style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
                  <span>{poolId}</span>
                  <span className="mono-tech">
                    ${usdPerHr.toFixed(2)}/h ({sharePct.toFixed(1)}%)
                  </span>
                </div>
                <div className="meter-track">
                  <div className={`meter-fill ${fillClass}`} style={{ width: `${sharePct}%` }} />
                </div>
              </div>
            );
          })
        )}
      </div>

      {/* Overflow Per-Minute Budget Guard */}
      <div className="kpi-box" style={{ gap: 6 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span className="caption" style={{ fontWeight: 600 }}>
            Cloud Overflow Per-Minute Spend Cap
          </span>
          <span className="mono-tech" style={{ fontSize: 12.5 }}>
            ${economics.overflow_spend_last_min_usd.toFixed(2)} / $
            {economics.overflow_cap_per_min_usd.toFixed(2)} min
          </span>
        </div>
        <div className="meter-track">
          <div
            className={`meter-fill ${
              overflowPct >= 80 ? "meter-fill--warn" : "meter-fill--overflow"
            }`}
            style={{ width: `${overflowPct}%` }}
          />
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
          <span className="caption">
            Session Spend:{" "}
            <span className="mono-tech">${economics.overflow_spend_session_usd.toFixed(2)}</span>
          </span>
          <span className="caption">
            Overflow Ratio:{" "}
            <span className="mono-tech">
              {economics.overflow_token_ratio_pct === null
                ? "Not measured"
                : `${economics.overflow_token_ratio_pct.toFixed(1)}%`}
            </span>
          </span>
        </div>
      </div>

      <footer className="caption" style={{ borderTop: "1px solid var(--border-hairline)", paddingTop: 8 }}>
        Unit economics grounding: Computed strictly from real metered token counters and verified
        EC2 Spot pricing. Unmeasured metrics stay null ("Not measured") until live silicon traffic
        flows in Gate 2.
      </footer>
    </section>
  );
}
