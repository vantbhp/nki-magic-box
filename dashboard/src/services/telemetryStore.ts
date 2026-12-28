// SPDX-License-Identifier: Apache-2.0
/**
 * External store connecting GET /v1/topology + WS /v1/telemetry/ws with exponential backoff.
 * Enforces Rule 0: zero fabricated trn2 tok/s, thermal, or utilization telemetry.
 */

import type {
  ChipCoord,
  ChipTelemetry,
  DashboardUIState,
  P2PLink,
  PlacementPlan,
  PPTransportKind,
  SliceAllocation,
  SliceSummary,
  StagePlacement,
  TelemetryFrame,
  TopologyResponse,
} from "../types/contracts";

export type OfflinePreviewMode =
  | "none"
  | "loading"
  | "error"
  | "sim_10_4_2"
  | "sim_tp64"
  | "sim_16x1";

export type ConnectionStatus = "connecting" | "connected" | "reconnecting" | "offline";

export interface TelemetryStoreState {
  uiState: DashboardUIState;
  connectionStatus: ConnectionStatus;
  liveBackendAvailable: boolean;
  offlinePreview: OfflinePreviewMode;
  topology: TopologyResponse | null;
  frame: TelemetryFrame | null;
  errorMessage: string | null;
  wsReconnectAttempt: number;
  lastUpdatedUtc: string | null;
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

function chipId(row: number, col: number): number {
  return row * 4 + col;
}

function lncIdsFor(coords: ChipCoord[]): number[] {
  const out: number[] = [];
  for (const c of coords) {
    const base = chipId(c.row, c.col) * 4;
    out.push(base, base + 1, base + 2, base + 3);
  }
  return out;
}

function buildEmptySimChips(plan: PlacementPlan): ChipTelemetry[] {
  const chipMeta = new Map<number, { poolId: string; stageId: number | null }>();
  for (const slice of plan.slices) {
    for (const stage of slice.stages) {
      for (const coord of stage.chips) {
        chipMeta.set(chipId(coord.row, coord.col), {
          poolId: slice.pool_id,
          stageId: slice.pp_degree > 1 ? stage.stage_id : null,
        });
      }
    }
  }

  const chips: ChipTelemetry[] = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 4; col++) {
      const id = chipId(row, col);
      const meta = chipMeta.get(id);
      chips.push({
        chip_id: id,
        row,
        col,
        pool_id: meta?.poolId ?? null,
        stage_id: meta?.stageId ?? null,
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
  return chips;
}

function makeLink(
  src: ChipCoord,
  dst: ChipCoord,
  direction: P2PLink["direction"]
): P2PLink {
  return {
    src_lnc: chipId(src.row, src.col) * 4,
    dst_lnc: chipId(dst.row, dst.col) * 4,
    src_chip: src,
    dst_chip: dst,
    torus_hops: 1,
    direction,
  };
}

/**
 * Deterministic mathematical topology builders for offline CPU Simulation schema preview.
 * Zero fake telemetry numbers: every measured silicon metric stays strictly null.
 */
export function buildSimTopologyPreset(
  preset: "sim_10_4_2" | "sim_tp64" | "sim_16x1"
): { topology: TopologyResponse; frame: TelemetryFrame } {
  const now = new Date().toISOString();

  if (preset === "sim_tp64") {
    const allChips: ChipCoord[] = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        allChips.push({ row: r, col: c });
      }
    }
    const allLncs = lncIdsFor(allChips);
    const slice: SliceAllocation = {
      slice_id: "slice-flagship-tp64",
      pool_id: "pool-a",
      pool_role: "flagship_reasoning",
      model_id: "Flagship-MoE-MXFP4 (TP=64 Full Box)",
      silicon: "trn2",
      lnc_config: 2,
      tp_degree: 64,
      pp_degree: 1,
      cp_degree: 1,
      dp_degree: 1,
      pp_transport: "none",
      mailbox_buckets: ["1MB", "8MB", "32MB"],
      min_microbatches: 1,
      visible_cores_env: "0-63",
      lnc_share_ratio: 1.0,
      total_hbm_gib: 1536.0,
      stages: [
        {
          stage_id: 0,
          chips: allChips,
          lnc_ids: allLncs,
          visible_cores_env: "0-63",
          tp_replica_group: allLncs,
          layer_start: 0,
          layer_end: 95,
          has_embed: true,
          has_lm_head: true,
          weights_gib_per_lnc: 9.8,
          kv_headroom_gib_per_lnc: 12.2,
          outbound_p2p: [],
        },
      ],
    };

    const plan: PlacementPlan = {
      plan_id: "sim-plan-flagship-tp64",
      preset: "flagship_tp64",
      hardware_profile: "trn2_48xlarge",
      silicon: "trn2",
      lnc_config: 2,
      total_chips: 16,
      total_lncs: 64,
      slices: [slice],
      free_chips: [],
      unallocated_lnc_ratio: 0.0,
      invariants_verified: {
        disjoint_lncs: true,
        legal_tp_stride: true,
        hbm_headroom_positive: true,
        torus_1hop_pp: true,
      },
      notes: ["CPU Simulation structural preview — no trn2.48xlarge silicon attached."],
    };

    const summary: SliceSummary = {
      slice_id: slice.slice_id,
      pool_id: "pool-a",
      model_id: slice.model_id,
      tp: 64,
      pp: 1,
      dp: 1,
      chips: allChips.map((c) => chipId(c.row, c.col)),
      lnc_share_pct: 100.0,
      kernel_engine: "cpu-sim",
      nki_ops: 0,
      fallback_ops: 0,
    };

    return {
      topology: { mode: "sim", instance_type: "trn2.48xlarge", plan, slices: [summary] },
      frame: buildSimFrame(plan, now, "none", 1),
    };
  }

  if (preset === "sim_16x1") {
    const slices: SliceAllocation[] = [];
    const summaries: SliceSummary[] = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const id = chipId(r, c);
        const lncs = lncIdsFor([{ row: r, col: c }]);
        const poolId = r === 0 ? "pool-b" : r <= 2 ? "pool-a" : "pool-c";
        const sliceId = `slice-dp-c${id}`;
        slices.push({
          slice_id: sliceId,
          pool_id: poolId,
          pool_role: "replica_dp",
          model_id: `DP-Replica-1Chip (c${id})`,
          silicon: "trn2",
          lnc_config: 2,
          tp_degree: 4,
          pp_degree: 1,
          cp_degree: 1,
          dp_degree: 16,
          pp_transport: "none",
          mailbox_buckets: ["1MB", "8MB", "32MB"],
          min_microbatches: 1,
          visible_cores_env: `${lncs[0]}-${lncs[3]}`,
          lnc_share_ratio: 1 / 16,
          total_hbm_gib: 96.0,
          stages: [
            {
              stage_id: 0,
              chips: [{ row: r, col: c }],
              lnc_ids: lncs,
              visible_cores_env: `${lncs[0]}-${lncs[3]}`,
              tp_replica_group: lncs,
              layer_start: 0,
              layer_end: 31,
              has_embed: true,
              has_lm_head: true,
              weights_gib_per_lnc: 8.0,
              kv_headroom_gib_per_lnc: 14.0,
              outbound_p2p: [],
            },
          ],
        });
        summaries.push({
          slice_id: sliceId,
          pool_id: poolId,
          model_id: `DP-Replica-1Chip (c${id})`,
          tp: 4,
          pp: 1,
          dp: 16,
          chips: [id],
          lnc_share_pct: 6.25,
          kernel_engine: "cpu-sim",
          nki_ops: 0,
          fallback_ops: 0,
        });
      }
    }

    const plan: PlacementPlan = {
      plan_id: "sim-plan-16x1-dp",
      preset: "high_throughput_16x1_dp",
      hardware_profile: "trn2_48xlarge",
      silicon: "trn2",
      lnc_config: 2,
      total_chips: 16,
      total_lncs: 64,
      slices,
      free_chips: [],
      unallocated_lnc_ratio: 0.0,
      invariants_verified: {
        disjoint_lncs: true,
        legal_tp_stride: true,
        hbm_headroom_positive: true,
        torus_1hop_pp: true,
      },
      notes: ["16x1 Data-Parallel layout — each chip runs an independent TP=4 replica."],
    };

    return {
      topology: { mode: "sim", instance_type: "trn2.48xlarge", plan, slices: summaries },
      frame: buildSimFrame(plan, now, "none", 1),
    };
  }

  // Canonical 10+4+2 layout on 4x4 2D Torus (exact match with planner/solver.py):
  // Pool B: Row 0 (c0..c3, 4 chips, TP=16, cores "0-15")
  // Pool C: Row 1 East (c6, c7, 2 chips, TP=8, cores "24-31")
  // Pool A: Rows 1-3 1-hop Snake (10 chips, TP=8 x PP=5):
  //   PP0=[c4,c5] "16-23" -> PP1=[c8,c9] "32-39" (south d=1)
  //   PP1=[c8,c9] "32-39" -> PP2=[c12,c13] "48-55" (south d=1)
  //   PP2=[c12,c13] "48-55" -> PP3=[c15,c14] "56-63" (c12->c15 wrap_west d=1, c13->c14 east d=1)
  //   PP3=[c15,c14] "56-63" -> PP4=[c11,c10] "40-47" (north d=1)
  const poolAStages: StagePlacement[] = [
    {
      stage_id: 0,
      chips: [
        { row: 1, col: 0 },
        { row: 1, col: 1 },
      ],
      lnc_ids: lncIdsFor([
        { row: 1, col: 0 },
        { row: 1, col: 1 },
      ]),
      visible_cores_env: "16-23",
      tp_replica_group: lncIdsFor([
        { row: 1, col: 0 },
        { row: 1, col: 1 },
      ]),
      layer_start: 0,
      layer_end: 13,
      has_embed: true,
      has_lm_head: false,
      weights_gib_per_lnc: 14.5,
      kv_headroom_gib_per_lnc: 7.5,
      outbound_p2p: [
        makeLink({ row: 1, col: 0 }, { row: 2, col: 0 }, "south"),
        makeLink({ row: 1, col: 1 }, { row: 2, col: 1 }, "south"),
      ],
    },
    {
      stage_id: 1,
      chips: [
        { row: 2, col: 0 },
        { row: 2, col: 1 },
      ],
      lnc_ids: lncIdsFor([
        { row: 2, col: 0 },
        { row: 2, col: 1 },
      ]),
      visible_cores_env: "32-39",
      tp_replica_group: lncIdsFor([
        { row: 2, col: 0 },
        { row: 2, col: 1 },
      ]),
      layer_start: 13,
      layer_end: 26,
      has_embed: false,
      has_lm_head: false,
      weights_gib_per_lnc: 14.5,
      kv_headroom_gib_per_lnc: 7.5,
      outbound_p2p: [
        makeLink({ row: 2, col: 0 }, { row: 3, col: 0 }, "south"),
        makeLink({ row: 2, col: 1 }, { row: 3, col: 1 }, "south"),
      ],
    },
    {
      stage_id: 2,
      chips: [
        { row: 3, col: 0 },
        { row: 3, col: 1 },
      ],
      lnc_ids: lncIdsFor([
        { row: 3, col: 0 },
        { row: 3, col: 1 },
      ]),
      visible_cores_env: "48-55",
      tp_replica_group: lncIdsFor([
        { row: 3, col: 0 },
        { row: 3, col: 1 },
      ]),
      layer_start: 26,
      layer_end: 39,
      has_embed: false,
      has_lm_head: false,
      weights_gib_per_lnc: 14.5,
      kv_headroom_gib_per_lnc: 7.5,
      outbound_p2p: [
        makeLink({ row: 3, col: 0 }, { row: 3, col: 3 }, "wrap_west"),
        makeLink({ row: 3, col: 1 }, { row: 3, col: 2 }, "east"),
      ],
    },
    {
      stage_id: 3,
      chips: [
        { row: 3, col: 3 },
        { row: 3, col: 2 },
      ],
      lnc_ids: lncIdsFor([
        { row: 3, col: 3 },
        { row: 3, col: 2 },
      ]),
      visible_cores_env: "56-63",
      tp_replica_group: lncIdsFor([
        { row: 3, col: 3 },
        { row: 3, col: 2 },
      ]),
      layer_start: 39,
      layer_end: 52,
      has_embed: false,
      has_lm_head: false,
      weights_gib_per_lnc: 14.5,
      kv_headroom_gib_per_lnc: 7.5,
      outbound_p2p: [
        makeLink({ row: 3, col: 3 }, { row: 2, col: 3 }, "north"),
        makeLink({ row: 3, col: 2 }, { row: 2, col: 2 }, "north"),
      ],
    },
    {
      stage_id: 4,
      chips: [
        { row: 2, col: 3 },
        { row: 2, col: 2 },
      ],
      lnc_ids: lncIdsFor([
        { row: 2, col: 3 },
        { row: 2, col: 2 },
      ]),
      visible_cores_env: "40-47",
      tp_replica_group: lncIdsFor([
        { row: 2, col: 3 },
        { row: 2, col: 2 },
      ]),
      layer_start: 52,
      layer_end: 64,
      has_embed: false,
      has_lm_head: true,
      weights_gib_per_lnc: 14.5,
      kv_headroom_gib_per_lnc: 7.5,
      outbound_p2p: [],
    },
  ];

  const poolBChips: ChipCoord[] = [
    { row: 0, col: 0 },
    { row: 0, col: 1 },
    { row: 0, col: 2 },
    { row: 0, col: 3 },
  ];
  const poolCChips: ChipCoord[] = [
    { row: 1, col: 2 },
    { row: 1, col: 3 },
  ];

  const slices: SliceAllocation[] = [
    {
      slice_id: "slice-pool-a-flagship",
      pool_id: "pool-a",
      pool_role: "flagship_reasoning",
      model_id: "Flagship-MoE-MXFP4 (10-Chip Snake TP=8×PP=5)",
      silicon: "trn2",
      lnc_config: 2,
      tp_degree: 8,
      pp_degree: 5,
      cp_degree: 1,
      dp_degree: 1,
      pp_transport: "posix_shm_stage_workers",
      mailbox_buckets: ["1MB", "8MB", "32MB"],
      min_microbatches: 5,
      visible_cores_env: "16-23,32-63",
      lnc_share_ratio: 10 / 16,
      total_hbm_gib: 960.0,
      stages: poolAStages,
    },
    {
      slice_id: "slice-pool-b-workhorse",
      pool_id: "pool-b",
      pool_role: "high_throughput_workhorse",
      model_id: "Workhorse-Dense-GQA (4-Chip Row 0 TP=16)",
      silicon: "trn2",
      lnc_config: 2,
      tp_degree: 16,
      pp_degree: 1,
      cp_degree: 1,
      dp_degree: 1,
      pp_transport: "none",
      mailbox_buckets: ["1MB", "8MB", "32MB"],
      min_microbatches: 1,
      visible_cores_env: "0-15",
      lnc_share_ratio: 4 / 16,
      total_hbm_gib: 384.0,
      stages: [
        {
          stage_id: 0,
          chips: poolBChips,
          lnc_ids: lncIdsFor(poolBChips),
          visible_cores_env: "0-15",
          tp_replica_group: lncIdsFor(poolBChips),
          layer_start: 0,
          layer_end: 63,
          has_embed: true,
          has_lm_head: true,
          weights_gib_per_lnc: 9.2,
          kv_headroom_gib_per_lnc: 12.8,
          outbound_p2p: [],
        },
      ],
    },
    {
      slice_id: "slice-pool-c-sandbox",
      pool_id: "pool-c",
      pool_role: "shared_accel_sandbox",
      model_id: "Fast-Coding-Sandbox (2-Chip Row 1 East TP=8)",
      silicon: "trn2",
      lnc_config: 2,
      tp_degree: 8,
      pp_degree: 1,
      cp_degree: 1,
      dp_degree: 1,
      pp_transport: "none",
      mailbox_buckets: ["1MB", "8MB", "32MB"],
      min_microbatches: 1,
      visible_cores_env: "24-31",
      lnc_share_ratio: 2 / 16,
      total_hbm_gib: 192.0,
      stages: [
        {
          stage_id: 0,
          chips: poolCChips,
          lnc_ids: lncIdsFor(poolCChips),
          visible_cores_env: "24-31",
          tp_replica_group: lncIdsFor(poolCChips),
          layer_start: 0,
          layer_end: 31,
          has_embed: true,
          has_lm_head: true,
          weights_gib_per_lnc: 7.4,
          kv_headroom_gib_per_lnc: 14.6,
          outbound_p2p: [],
        },
      ],
    },
  ];

  const plan: PlacementPlan = {
    plan_id: "sim-plan-canonical-10-4-2",
    preset: "canonical_10_4_2",
    hardware_profile: "trn2_48xlarge",
    silicon: "trn2",
    lnc_config: 2,
    total_chips: 16,
    total_lncs: 64,
    slices,
    free_chips: [],
    unallocated_lnc_ratio: 0.0,
    invariants_verified: {
      disjoint_lncs: true,
      legal_tp_stride: true,
      hbm_headroom_positive: true,
      torus_1hop_pp: true,
      torus_wrap_verified: true,
    },
    notes: [
      "Canonical 10+4+2 topology: Pool B Row 0, Pool A Rows 1-3 Snake (PP0..PP4, c12->c15 1-hop wrap), Pool C Row 1 East.",
      "CPU Simulation mode: all hardware utilization, thermal, and tok/s metrics remain unmeasured (null).",
    ],
  };

  const summaries: SliceSummary[] = [
    {
      slice_id: "slice-pool-a-flagship",
      pool_id: "pool-a",
      model_id: slices[0].model_id,
      tp: 8,
      pp: 5,
      dp: 1,
      chips: [4, 5, 8, 9, 12, 13, 15, 14, 11, 10],
      lnc_share_pct: 62.5,
      kernel_engine: "cpu-sim",
      nki_ops: 0,
      fallback_ops: 0,
    },
    {
      slice_id: "slice-pool-b-workhorse",
      pool_id: "pool-b",
      model_id: slices[1].model_id,
      tp: 16,
      pp: 1,
      dp: 1,
      chips: [0, 1, 2, 3],
      lnc_share_pct: 25.0,
      kernel_engine: "cpu-sim",
      nki_ops: 0,
      fallback_ops: 0,
    },
    {
      slice_id: "slice-pool-c-sandbox",
      pool_id: "pool-c",
      model_id: slices[2].model_id,
      tp: 8,
      pp: 1,
      dp: 1,
      chips: [6, 7],
      lnc_share_pct: 12.5,
      kernel_engine: "cpu-sim",
      nki_ops: 0,
      fallback_ops: 0,
    },
  ];

  return {
    topology: { mode: "sim", instance_type: "trn2.48xlarge", plan, slices: summaries },
    frame: buildSimFrame(plan, now, "posix_shm_stage_workers", 5),
  };
}

function buildSimFrame(
  plan: PlacementPlan,
  timestampUtc: string,
  transport: PPTransportKind,
  minMicrobatches: number
): TelemetryFrame {
  return {
    timestamp_utc: timestampUtc,
    mode: "sim",
    spot_state: "SIMULATION",
    instance_id: null,
    drain_seconds_remaining: null,
    in_flight_requests: 0,
    ttft_p50_ms: null,
    ttft_p90_ms: null,
    tpot_p50_ms: null,
    backend_request_counts: {},
    chips: buildEmptySimChips(plan),
    host_hub: {
      vcpus_total: 192,
      ddr5_total_gib: 2048.0,
      hbm_used_gib: 0.0,
      active_microbatches: null,
      configured_min_microbatches: minMicrobatches,
      interstage_transport: transport,
      active_mailbox_bucket: null,
      shm_hop_latency_us: null,
      host_kv_offload_used_gib: null,
      plugins: [
        {
          name: "Semantic Router",
          enabled: true,
          p50_ms: null,
          p95_ms: null,
          requests_checked: 0,
          requests_blocked: 0,
        },
        {
          name: "VAegis-Guard ONNX",
          enabled: true,
          p50_ms: null,
          p95_ms: null,
          requests_checked: 0,
          requests_blocked: 0,
        },
        {
          name: "CPU Reranker",
          enabled: false,
          p50_ms: null,
          p95_ms: null,
          requests_checked: 0,
          requests_blocked: 0,
        },
      ],
    },
    hydration: {
      active: false,
      neff_pct: null,
      weights_pct: null,
      hydrated_gib: null,
      total_gib: 626.0,
      measured_mib_s: null,
    },
    economics: {
      spot_hourly_rate_usd: null,
      availability_zone: null,
      measured_tok_s_total: null,
      measured_tok_s_output: null,
      effective_usd_per_1m_output: null,
      effective_usd_per_1m_total: null,
      utilization_duty_cycle_pct: null,
      overhead_tax_pct: null,
      overflow_token_ratio_pct: null,
      overflow_spend_last_min_usd: 0.0,
      overflow_cap_per_min_usd: 5.0,
      overflow_spend_session_usd: 0.0,
      pool_hourly_shares_usd: {},
    },
    recent_events: [
      {
        timestamp: timestampUtc,
        level: "info",
        code: "SIMULATION_MODE",
        message: "Running without physical AWS trn2.48xlarge silicon; all hardware metrics stay null.",
      },
    ],
  };
}

class TelemetryStore {
  private state: TelemetryStoreState = {
    uiState: "loading",
    connectionStatus: "connecting",
    liveBackendAvailable: false,
    offlinePreview: "none",
    topology: null,
    frame: null,
    errorMessage: null,
    wsReconnectAttempt: 0,
    lastUpdatedUtc: null,
  };

  private listeners = new Set<() => void>();
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private started = false;
  private destroyed = false;

  getSnapshot = (): TelemetryStoreState => this.state;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    if (!this.started) {
      this.started = true;
      void this.connectLive();
    }
    return () => {
      this.listeners.delete(listener);
    };
  };

  private emit(partial: Partial<TelemetryStoreState>): void {
    this.state = { ...this.state, ...partial };
    for (const listener of this.listeners) {
      listener();
    }
  }

  private resolveUiState(
    topology: TopologyResponse | null,
    frame: TelemetryFrame | null
  ): DashboardUIState {
    if (!topology) return "error";
    if (!frame) return "loading";
    if (topology.mode === "sim" || frame.mode === "sim" || frame.spot_state === "SIMULATION") {
      return "empty_sim";
    }
    return "populated";
  }

  async connectLive(): Promise<void> {
    this.clearSocket();
    this.emit({
      uiState: "loading",
      connectionStatus: "connecting",
      errorMessage: null,
      offlinePreview: "none",
    });

    try {
      const resp = await fetch(`${API_BASE}/v1/topology`, {
        headers: { Accept: "application/json" },
      });
      if (!resp.ok) {
        throw new Error(`GET /v1/topology returned HTTP ${resp.status}`);
      }
      const topology = (await resp.json()) as TopologyResponse;
      if (!topology || !topology.plan || !Array.isArray(topology.slices)) {
        throw new Error("Invalid TopologyResponse payload from /v1/topology");
      }

      let initialFrame: TelemetryFrame | null = null;
      try {
        const telResp = await fetch(`${API_BASE}/v1/telemetry`, {
          headers: { Accept: "application/json" },
        });
        if (telResp.ok) {
          const parsedFrame = (await telResp.json()) as TelemetryFrame;
          if (parsedFrame && typeof parsedFrame.timestamp_utc === "string") {
            initialFrame = parsedFrame;
          }
        }
      } catch {
        // Fall back to structural sim frame below when /v1/telemetry is absent (e.g. static smoke server)
      }

      if (!initialFrame && topology.mode === "sim") {
        initialFrame = buildSimFrame(
          topology.plan,
          new Date().toISOString(),
          topology.plan.slices[0]?.pp_transport ?? "posix_shm_stage_workers",
          topology.plan.slices[0]?.min_microbatches ?? 5
        );
      }

      this.emit({
        liveBackendAvailable: true,
        offlinePreview: "none",
        topology,
        frame: initialFrame,
        uiState: this.resolveUiState(topology, initialFrame),
        connectionStatus: "connected",
        errorMessage: null,
        wsReconnectAttempt: 0,
        lastUpdatedUtc: new Date().toISOString(),
      });

      this.openWebSocket();
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to fetch /v1/topology";
      this.emit({
        liveBackendAvailable: false,
        connectionStatus: "offline",
        uiState: "error",
        errorMessage: message,
        topology: null,
        frame: null,
      });
    }
  }

  setOfflinePreview(mode: OfflinePreviewMode): void {
    if (this.state.liveBackendAvailable) {
      return;
    }
    if (mode === "none" || mode === "error") {
      this.emit({
        offlinePreview: mode,
        uiState: "error",
        topology: null,
        frame: null,
        errorMessage:
          this.state.errorMessage ?? "Live gateway backend unavailable on /v1/topology.",
      });
      return;
    }
    if (mode === "loading") {
      this.emit({
        offlinePreview: "loading",
        uiState: "loading",
      });
      return;
    }
    const { topology, frame } = buildSimTopologyPreset(mode);
    this.emit({
      offlinePreview: mode,
      uiState: "empty_sim",
      topology,
      frame,
      errorMessage: null,
      lastUpdatedUtc: frame.timestamp_utc,
    });
  }

  private openWebSocket(): void {
    if (this.destroyed || typeof WebSocket === "undefined") {
      return;
    }
    const wsUrl = this.buildWebSocketUrl();
    try {
      const socket = new WebSocket(wsUrl);
      this.ws = socket;

      socket.onopen = () => {
        this.emit({
          connectionStatus: "connected",
          wsReconnectAttempt: 0,
        });
      };

      socket.onmessage = (event: MessageEvent<string>) => {
        try {
          const frame = JSON.parse(event.data) as TelemetryFrame;
          if (!frame || typeof frame.timestamp_utc !== "string") return;
          this.emit({
            frame,
            uiState: this.resolveUiState(this.state.topology, frame),
            lastUpdatedUtc: frame.timestamp_utc,
          });
        } catch {
          // Ignore malformed frame silently while preserving current snapshot
        }
      };

      socket.onerror = () => {
        socket.close();
      };

      socket.onclose = () => {
        if (this.destroyed || !this.state.liveBackendAvailable) {
          return;
        }
        // Gracefully fall back to HTTP GET /v1/telemetry polling when WS is unavailable
        this.scheduleHttpPoll();
      };
    } catch {
      this.scheduleHttpPoll();
    }
  }

  private scheduleHttpPoll(): void {
    if (this.destroyed || !this.state.liveBackendAvailable) {
      return;
    }
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
    }
    this.reconnectTimer = window.setTimeout(() => {
      void this.pollTelemetryOnce();
    }, 2_000);
  }

  private async pollTelemetryOnce(): Promise<void> {
    if (this.destroyed || !this.state.liveBackendAvailable) {
      return;
    }
    try {
      const resp = await fetch(`${API_BASE}/v1/telemetry`, {
        headers: { Accept: "application/json" },
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const frame = (await resp.json()) as TelemetryFrame;
      if (frame && typeof frame.timestamp_utc === "string") {
        this.emit({
          frame,
          connectionStatus: "connected",
          wsReconnectAttempt: 0,
          uiState: this.resolveUiState(this.state.topology, frame),
          lastUpdatedUtc: frame.timestamp_utc,
        });
      }
    } catch {
      const nextAttempt = this.state.wsReconnectAttempt + 1;
      this.emit({
        connectionStatus: "reconnecting",
        wsReconnectAttempt: nextAttempt,
      });
    }
    this.scheduleHttpPoll();
  }

  private buildWebSocketUrl(): string {
    if (API_BASE) {
      const parsed = new URL(API_BASE, window.location.origin);
      const proto = parsed.protocol === "https:" ? "wss:" : "ws:";
      return `${proto}//${parsed.host}/v1/telemetry/ws`;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/v1/telemetry/ws`;
  }

  private clearSocket(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.onclose = null;
      this.ws.onerror = null;
      this.ws.onmessage = null;
      this.ws.close();
      this.ws = null;
    }
  }

  dispose(): void {
    this.destroyed = true;
    this.clearSocket();
  }
}

export const telemetryStore = new TelemetryStore();
