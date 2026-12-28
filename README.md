# nki-magic-box

[![Gate 1 CI](https://github.com/vantbhp/nki-magic-box/actions/workflows/gate1-ci.yml/badge.svg)](https://github.com/vantbhp/nki-magic-box/actions/workflows/gate1-ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Stage: v0.1.0-gate1](https://img.shields.io/badge/Stage-v0.1.0--gate1-B45309.svg)](https://github.com/vantbhp/nki-magic-box/releases/tag/v0.1.0-gate1)

Clean-room Apache-2.0 (`0` `vllm-neuron` dependency) pre-silicon topology planner, multi-stage runtime/control-plane scaffold, and CPU-simulated NKI kernel suite targeting AWS Trainium2 (`trn2.48xlarge`).

Today, this repository runs end-to-end on CPU (`$0` AWS cost) for placement verification, NKI `0.8.1` CPU simulation, bounded `neuronx-cc 2.29` micro-kernel compilation (`--target trn2 --lnc 2`), and interactive API/UI dry-runs (`--simulate`). Physical `trn2.48xlarge` silicon execution and serving benchmarks (`tok/s`, `TTFT`, `TPOT`, `$/1M tokens`) have not been run yet and are gated on AWS Service Quota `L-6B0D517C` (`us-east-2`).

---

## Current Status

Gate 2 hardware bring-up prioritizes two Golden Paths:
1. **`CANONICAL_10_4_2` (`trn2.48xlarge`):** `Amazon-FMR/Ergo` (MXFP4) on a 10-chip `PP=5 × TP=8` path co-located with Pool B (4 chips, `TP=16`) and Pool C (2 chips).
2. **Single-Chip & `16×1` DP Baseline:** Small/medium models (`Qwen4-35B-A3B` FP8, `BGE-M3`) on 1-chip `trn1`/`trn2` profiles and `HIGH_THROUGHPUT_16X1_DP`.

| Component | Current State | Evidence |
| :--- | :--- | :--- |
| 4×4 2D Torus planner, HBM/KV analytical model & 5 formal invariants | **CPU Tested** *(modeled topology)* | `src/nki_box/planner/`, `tests/unit/test_torus_invariants.py` |
| OCP MXFP4 codec (E2M1/E8M0, N-Pair) & NumPy reference oracles | **CPU Tested** | `src/nki_box/kernels/mxfp4/format_ocp.py`, `tests/unit/test_ocp_mxfp4_bitexact.py` |
| 5 NKI `0.8.1` primitive kernels (`nki.simulate`, `nki.multi_rank_simulate`) | **CPU Tested** *(CI Linux `x86_64`)* | `src/nki_box/kernels/`, `tests/sim/test_sim_*.py` |
| Bounded `trn2` `LNC=2` micro-graph compile (`neuronx-cc 2.29`, `linear` + `coloring`) | **CPU Tested** *(6/6 `.neff`, `0 B` spill)* | `scripts/ci/compile_trn2_microkernels.py`, `scripts/ci/verify_neff_artifacts.py` |
| 5-stage POSIX SHM multiprocessing ring (`PosixShmSpscRing`) | **CPU Tested** *(synthetic affine stage step)* | `src/nki_box/kernels/comm/shm_ring.py`, `src/nki_box/runtime/stage_worker.py`, `tests/unit/test_cache_and_runtime.py` |
| RFC 8785 JCS cache keys & local atomic SHA-256 hydrator | **CPU Tested** *(local FS; S3 live pending)* | `src/nki_box/cache/`, `tests/unit/test_cache_and_runtime.py` |
| OpenAI + Anthropic Gateway (`--simulate`), Fail-Closed PII Firewall, Spot FSM & Dashboard | **CPU Tested** *(simulated backend)* | `src/nki_box/gateway/`, `control_plane/src/core/`, `tests/gateway/`, `tests/chaos/`, `scripts/ci/dashboard_smoke.mjs` |
| Model archetype detector, YAML weight mappers (`15` configs) & fallback router | **Scaffold** *(unverified against real `.safetensors`)* | `src/nki_box/archetypes/`, `configs/archetypes/`, `tests/unit/test_archetype_mapper.py` |
| NxDI `NeuronConfig` builder, slice env launcher, Host DDR5 KV/tiering & AWS IaC | **Scaffold** *(no live NxDI / Terraform apply)* | `src/nki_box/runtime/nxdi_worker.py`, `host_kv_offload.py`, `expert_tiering.py`, `infra/aws/us-east-2/main.tf` |
| Full-model `.neff` compile, `NeuronLink-v3` collectives, `.ntff` profiling & serving benchmarks | **Pending Silicon (Gate 2)** | `tests/silicon_parity/test_gate2_silicon_parity.py`, `docs/GATE2_SILICON_CHECKLIST.md` |

---

## Architecture Overview

```mermaid
flowchart LR
  subgraph L3A["Layer 3A: External Control Plane (Outside Spot)"]
    GW["API Gateway\n(OpenAI + Anthropic SSE)"]
    PII["Fail-Closed PII Filter\n& Budget Cap"]
    FSM["6-State Spot FSM\n(Drain / Overflow / Switchback)"]
    OVF["Overflow Bridge\n(Bedrock / OpenRouter)"]
    UI["Web Dashboard\n(React 19 / Vite 8)"]
    GW --> PII --> FSM
    FSM -- "Spot ITN / Cold Boot" --> OVF
  end

  subgraph L3B["Layer 3B: In-Node Host Hub (192 vCPU, 2 TB DDR5)"]
    SCHED["Micro-Batch Scheduler\n(M >= 5, Chunked Prefill)"]
    PLUG["CPU Sidecars\n(Router, VAegis ONNX, Reranker)"]
    HYD["S3 VPC Endpoint Hydrator\n(JCS .neff + Weights)"]
  end

  subgraph TORUS["trn2.48xlarge — Modeled 4x4 2D Torus (16 Chips, 64 LNC @ LNC=2)"]
    PB["Pool B: Row 0\nc0..c3 (0-15, TP=16)"]
    PC["Pool C: Row 1 East\nc6..c7 (24-31, TP=8)"]
    PA["Pool A: Rows 1-3 Snake\nPP=5 x TP=8 (40 LNC)\nc4,5 -> c8,9 -> c12,13 -> c15,14 -> c11,10"]
  end

  FSM -- "Warm Spot" --> SCHED
  SCHED --> PLUG
  SCHED --> PA
  SCHED --> PB
  SCHED --> PC
  HYD -. "S3 Gateway Endpoint" .-> PA
  UI -. "GET /v1/topology + Telemetry" .-> SCHED
```

### `CANONICAL_10_4_2` Coordinate & Core Mapping

The table below reflects the exact placement emitted by `src/nki_box/planner/solver.py` and checked by `tests/unit/test_torus_invariants.py` (**validated against modeled 4×4 2D Torus topology; pending physical `trn2` runtime verification**).

| Pool / Stage | Chips (Rank Order) | `NEURON_RT_VISIBLE_CORES` | Parallelism | Outbound Transition (`Stage k -> k+1`) |
| :--- | :--- | :--- | :--- | :--- |
| Pool B | `c0(0,0), c1(0,1), c2(0,2), c3(0,3)` | `0-15` | `TP=16` | none |
| Pool C | `c6(1,2), c7(1,3)` | `24-31` | `TP=8` or `2×TP=4` | none |
| Pool A · S0 (L0–12, `embed`) | `c4(1,0), c5(1,1)` | `16-23` | `TP=8` | `c4->c8` (`south`, `d=1`), `c5->c9` (`south`, `d=1`) |
| Pool A · S1 (L13–25) | `c8(2,0), c9(2,1)` | `32-39` | `TP=8` | `c8->c12` (`south`, `d=1`), `c9->c13` (`south`, `d=1`) |
| Pool A · S2 (L26–38) | `c12(3,0), c13(3,1)` | `48-55` | `TP=8` | `c12->c15` (`wrap_west`, `d=1`), `c13->c14` (`east`, `d=1`) |
| Pool A · S3 (L39–51) | `c15(3,3), c14(3,2)` | `56-63` | `TP=8` | `c15->c11` (`north`, `d=1`), `c14->c10` (`north`, `d=1`) |
| Pool A · S4 (L52–63, `lm_head`) | `c11(2,3), c10(2,2)` | `40-47` | `TP=8` | terminal stage |

![Gate-1 CPU Dry-Run Dashboard Preview](docs/assets/dashboard-preview.png)

---

## Quick Start (Gate 1 — CPU Only, `$0` AWS Cost)

```bash
# 1. Install Python 3.11 dependencies and build the static dashboard
uv sync --extra dev
npm --prefix dashboard ci && npm --prefix dashboard run typecheck && npm --prefix dashboard run build

# 2. Validate modeled 4x4 Torus placement plans
uv run nki-box plan configs/stacks/canonical_10_4_2.yaml --strict
uv run nki-box plan configs/stacks/multi_16x1_qwen4.yaml --strict

# 3. Start interactive Gate-1 CPU dry-run (OpenAI/Anthropic SSE + Dashboard at http://127.0.0.1:8000/)
uv run nki-box up configs/stacks/canonical_10_4_2.yaml --simulate

# 4. Run test suites and static hygiene checks
uv run pytest tests/unit tests/gateway tests/sim
uv run python scripts/ci/check_spdx.py
uv run python scripts/ci/check_clean_room.py
uv run python scripts/ci/anti_mockup_check.py
```

Observed output from `uv run nki-box plan configs/stacks/canonical_10_4_2.yaml --strict` (abridged):

```text
     NKI Magic Box Plan: canonical-10-4-2-production (trn2.48xlarge, trn2)
┏━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┓
┃ Slice   ┃ Pool   ┃ Model   ┃ TP×PP×… ┃ Visible ┃ Share % ┃ HBM GiB ┃ Transp… ┃
┡━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━┩
│ pool_a… │ pool_a │ ergo-1… │ 8×5×1   │ 16-23,… │   62.5% │   960.0 │ posix_… │
│ pool_b… │ pool_b │ qwen2.… │ 16×1×1  │ 0-15    │   25.0% │   384.0 │ none    │
│ pool_c… │ pool_c │ bge-m3… │ 8×1×1   │ 24-31   │   12.5% │   192.0 │ none    │
└─────────┴────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┘
    Placement Invariants
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃ Invariant        ┃ Status ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ I1_pow2_groups   │ PASS   │
│ I2_torus_strides │ PASS   │
│ I3_disjoint      │ PASS   │
│ I4_1hop_p2p      │ PASS   │
│ HBM_fit          │ PASS   │
└──────────────────┴────────┘
```

In `--simulate` mode, `/health`, SSE response payloads, `X-NKI-Simulation-Label` headers, and the Dashboard ribbon are stamped `[SIMULATION / GATE-1 CPU DRY-RUN]`, and all hardware telemetry fields remain `null`.

---

## Known Limitations & Gate 2 Silicon Plan

The following items cannot be validated without physical `trn2.48xlarge` hardware and are tracked in [docs/GATE2_SILICON_CHECKLIST.md](docs/GATE2_SILICON_CHECKLIST.md) and [docs/ISSUE_1_GATE2_TRACKING.md](docs/ISSUE_1_GATE2_TRACKING.md) pending AWS Service Quota `L-6B0D517C` (`us-east-2`):

- **`mxfp4_moe` SBUF tiling on `trn2` silicon:** Analytical SBUF footprint (`4.625 MiB / 28 MiB`) and `nki.simulate` functional parity pass on CPU, but DMA / GpSimd (`nisa.nc_n_gather`) / TensorE (`nc_matmul`) hardware overlap and actual `.ntff` spill behavior are unmeasured.
- **Full-model `neuronx-cc` compile latency & static bucketing:** Gate 1 CI compiles 3 bounded micro-graphs (`6/6` `.neff`s); full 64-layer MoE compile times and optimal `(batch, seq_len)` bucket grids remain unmeasured.
- **Physical `PP=5 × TP=8` collectives & `NEURON_RT_VISIBLE_CORES` isolation:** Modeled 1-hop Snake rank alignment (`[c15, c14]` and `[c11, c10]` on Stages 3–4) and Phase 2 `ncc.collective_permute` latency have not been exercised on NeuronLink-v3 hardware.
- **Serving performance & Spot failover:** No measured `tok/s`, `TTFT`, `TPOT`, `$/1M tokens`, `s5cmd` S3 VPC Endpoint hydration throughput, or live EC2 IMDSv2 2-minute interruption drain metrics exist yet.

---

## Repository Layout, Roadmap & License

```text
src/nki_box/       # contracts, planner, archetypes, kernels, runtime, cache, host_hub, gateway, cli
control_plane/     # Layer 3A external Spot FSM, PII filter, overflow adapters, ECS/CF manifests
configs/           # hardware profiles, stack YAMLs, archetype YAML mappers
dashboard/         # React 19 / Vite 8 / TypeScript 7 static SPA
infra/aws/         # us-east-2 Terraform scaffold (Zero-SSH SSM, S3 VPC Endpoint, 4h kill-switch)
scripts/ci/        # SPDX, clean-room, anti-mockup, trn2 micro-kernel compile & NEFF verification
tests/             # unit, sim (NKI 0.8.1), gateway, chaos, silicon_parity (Gate 2)
docs/              # GATE2_SILICON_CHECKLIST.md, ISSUE_1_GATE2_TRACKING.md, ROADMAP.md
```

- **Experimental tracks & long-term roadmap** (extended 15 YAML model mappers, `looped_recursive` / `multimodal_adapter` archetypes, `trn3` profile/op scaffold, Host DDR5 conditional table offload, and `Ergo-1.0-VN` fine-tuning): see [docs/ROADMAP.md](docs/ROADMAP.md).
- **Release history:** [CHANGELOG.md](CHANGELOG.md).
- **License:** Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
