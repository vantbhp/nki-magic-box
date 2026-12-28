// SPDX-License-Identifier: Apache-2.0
/**
 * Exact 1:1 TypeScript mirror of frozen Wave-0 Pydantic contracts:
 * - src/nki_box/contracts/hardware.py
 * - src/nki_box/contracts/placement.py
 * - src/nki_box/contracts/telemetry.py
 */

export type SiliconGen = "trn1" | "trn2" | "trn3";

export type StaticMailboxBucket = "1MB" | "8MB" | "32MB";

export type PresetKind =
  | "canonical_10_4_2"
  | "flagship_tp64"
  | "multi_model_8_4_4"
  | "high_throughput_16x1_dp"
  | "flex_multi_flagship"
  | "dev_single_chip_trn1"
  | "dev_single_chip_trn2";

export type PoolRole =
  | "flagship_reasoning"
  | "high_throughput_workhorse"
  | "shared_accel_sandbox"
  | "replica_dp"
  | "custom";

export type PPTransportKind =
  | "none"
  | "posix_shm_stage_workers"
  | "nki_comm_static_mailbox";

export type TorusDirection =
  | "north"
  | "south"
  | "east"
  | "west"
  | "wrap_west"
  | "wrap_east"
  | "wrap_north"
  | "wrap_south";

export interface ChipCoord {
  row: number;
  col: number;
}

export interface P2PLink {
  src_lnc: number;
  dst_lnc: number;
  src_chip: ChipCoord;
  dst_chip: ChipCoord;
  torus_hops: number;
  direction: TorusDirection;
}

export interface StagePlacement {
  stage_id: number;
  chips: ChipCoord[];
  lnc_ids: number[];
  visible_cores_env: string;
  tp_replica_group: number[];
  layer_start: number;
  layer_end: number;
  has_embed: boolean;
  has_lm_head: boolean;
  weights_gib_per_lnc: number;
  kv_headroom_gib_per_lnc: number;
  outbound_p2p: P2PLink[];
}

export interface SliceAllocation {
  slice_id: string;
  pool_id: string;
  pool_role: PoolRole;
  model_id: string;
  silicon: SiliconGen;
  lnc_config: 1 | 2;
  tp_degree: 1 | 2 | 4 | 8 | 16 | 32 | 64;
  pp_degree: number;
  cp_degree: 1 | 2 | 4 | 8;
  dp_degree: number;
  pp_transport: PPTransportKind;
  mailbox_buckets: StaticMailboxBucket[];
  min_microbatches: number;
  visible_cores_env: string;
  lnc_share_ratio: number;
  total_hbm_gib: number;
  stages: StagePlacement[];
}

export interface PlacementPlan {
  plan_id: string;
  preset: PresetKind;
  hardware_profile: string;
  silicon: SiliconGen;
  lnc_config: 1 | 2;
  total_chips: number;
  total_lncs: number;
  slices: SliceAllocation[];
  free_chips: ChipCoord[];
  unallocated_lnc_ratio: number;
  invariants_verified: Record<string, boolean>;
  notes: string[];
}

export type SpotState =
  | "WARM_SPOT"
  | "DRAINING_2MIN"
  | "OVERFLOW_ACTIVE"
  | "BOOTING_REPLACEMENT"
  | "HYDRATING_NEFF"
  | "SIMULATION";

export type KernelEngine =
  | "nki-native"
  | "nkilib"
  | "torchneuron-fallback"
  | "cpu-sim";

export interface ChipTelemetry {
  chip_id: number;
  row: number;
  col: number;
  pool_id: string | null;
  stage_id: number | null;
  lnc_utilization_pct: [number | null, number | null, number | null, number | null];
  hbm_used_gib: number | null;
  hbm_total_gib: number;
  temp_celsius: number | null;
  neuronlink_errors: number | null;
  kernel_engine: KernelEngine;
  neff_sha256_prefix: string | null;
}

export interface CPUPluginMetric {
  name: string;
  enabled: boolean;
  p50_ms: number | null;
  p95_ms: number | null;
  requests_checked: number;
  requests_blocked: number;
}

export interface HostHubTelemetry {
  vcpus_total: number;
  ddr5_total_gib: number;
  hbm_used_gib: number;
  active_microbatches: number | null;
  configured_min_microbatches: number;
  interstage_transport: PPTransportKind;
  active_mailbox_bucket: StaticMailboxBucket | null;
  shm_hop_latency_us: number | null;
  host_kv_offload_used_gib: number | null;
  plugins: CPUPluginMetric[];
}

export interface HydrationProgress {
  active: boolean;
  neff_pct: number | null;
  weights_pct: number | null;
  hydrated_gib: number | null;
  total_gib: number | null;
  measured_mib_s: number | null;
}

export interface EconomicsSnapshot {
  spot_hourly_rate_usd: number | null;
  availability_zone: string | null;
  measured_tok_s_total: number | null;
  measured_tok_s_output: number | null;
  effective_usd_per_1m_output: number | null;
  effective_usd_per_1m_total: number | null;
  utilization_duty_cycle_pct: number | null;
  overhead_tax_pct: number | null;
  overflow_token_ratio_pct: number | null;
  overflow_spend_last_min_usd: number;
  overflow_cap_per_min_usd: number;
  overflow_spend_session_usd: number;
  pool_hourly_shares_usd: Record<string, number>;
}

export interface SliceSummary {
  slice_id: string;
  pool_id: string;
  model_id: string;
  tp: number;
  pp: number;
  dp: number;
  chips: number[];
  lnc_share_pct: number;
  kernel_engine: KernelEngine;
  nki_ops: number;
  fallback_ops: number;
}

export interface TopologyResponse {
  mode: "silicon" | "sim";
  instance_type: string;
  plan: PlacementPlan;
  slices: SliceSummary[];
}

export interface TelemetryFrame {
  timestamp_utc: string;
  mode: "silicon" | "sim";
  spot_state: SpotState;
  instance_id: string | null;
  drain_seconds_remaining: number | null;
  in_flight_requests: number;
  ttft_p50_ms: number | null;
  ttft_p90_ms: number | null;
  tpot_p50_ms: number | null;
  backend_request_counts: Record<string, number>;
  chips: ChipTelemetry[];
  host_hub: HostHubTelemetry;
  hydration: HydrationProgress;
  economics: EconomicsSnapshot;
  recent_events: Record<string, string>[];
}

export type DashboardUIState = "loading" | "empty_sim" | "error" | "populated";
