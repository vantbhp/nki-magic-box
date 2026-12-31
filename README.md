# nki-magic-box

[![Gate 1 CI](https://github.com/vantbhp/nki-magic-box/actions/workflows/gate1-ci.yml/badge.svg)](https://github.com/vantbhp/nki-magic-box/actions/workflows/gate1-ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Stage: v0.1.2-gate1](https://img.shields.io/badge/Stage-v0.1.2--gate1-B45309.svg)](https://github.com/vantbhp/nki-magic-box/releases/tag/v0.1.2-gate1)

Clean-room Apache-2.0 (`0` `vllm-neuron` dependency) **inference and serving** toolkit targeting AWS Trainium2 (`trn2.48xlarge`): pre-silicon 4×4 2D Torus topology planner, `@nki.jit` NKI `0.8.1` forward kernels, `.safetensors` archetype weight mapper, and control-plane/runtime scaffolds.

Today, this repository runs on CPU (`$0` AWS cost) across a 2-stage Linux `x86_64` Gate 1 CI (`nki-sim` via `NKI_SIMULATOR=1` + `nki-compile` compiling the real `@nki.jit` kernels directly to `trn2` `LNC=2` `.neff` binaries). Physical `trn2.48xlarge` silicon execution and serving benchmarks (`tok/s`, `TTFT`, `TPOT`, `$/1M tokens`) have not been run yet and are gated on AWS Service Quota `L-6B0D517C` (`us-east-2`).

Scope note: this repository is currently **inference/serving only** (no NKI backward kernels and no training loop). Single-node Spot QLoRA for `Amazon-FMR/Ergo` MXFP4 (`626 GB` base + BF16 LoRA adapters + S3 checkpointing) is tracked as a separate milestone in [docs/ROADMAP.md](docs/ROADMAP.md).

---

## Current Status

Gate 2 hardware bring-up prioritizes two Golden Paths:
1. **`CANONICAL_10_4_2` (`trn2.48xlarge`):** `Amazon-FMR/Ergo` (MXFP4) on a 10-chip `PP=5 × TP=8` path co-located with Pool B (4 chips, `TP=16`) and Pool C (2 chips).
2. **Single-Chip & `16×1` DP Baseline:** Small/medium models (`Qwen4-35B-A3B` FP8, `BGE-M3`) on 1-chip `trn1`/`trn2` profiles and `HIGH_THROUGHPUT_16X1_DP`.

| Component | Current State | Evidence |
| :--- | :--- | :--- |
| 4×4 2D Torus planner, HBM/KV analytical model & 5 formal invariants | **CPU Tested** *(modeled topology)* | `src/nki_box/planner/`, `tests/unit/test_torus_invariants.py` |
| OCP MXFP4 codec (E2M1/E8M0, N-Pair) & NumPy reference oracles | **CPU Tested** | `src/nki_box/kernels/mxfp4/format_ocp.py`, `tests/unit/test_ocp_mxfp4_bitexact.py` |
| 5 `@nki.jit` forward kernels (`trn2_fused_moe_gemm` BF16/FP8 `double_row` + LUT256/ALU, tiled GQA causal `flash_attn`, single-step DeltaNet `linear_ssm_decode`, `fused_rmsnorm_quant`, `nki_comm_p2p`) | **CPU Simulated (`nki-sim`)** *(CI Linux `x86_64`, `NKI_SIMULATOR=1`)* | `src/nki_box/kernels/`, `tests/sim/test_sim_*.py` |
| 1-layer `Amazon-FMR/Ergo` MXFP4 `.safetensors` vertical slice (`rmsnorm -> gqa_attn -> mxfp4_moe`) | **CPU Simulated (`nki-sim`)** *(scaled dims, exact Ergo schema)* | `src/nki_box/archetypes/yaml_mapper.py`, `tests/sim/test_ergo_layer_vertical_slice.py` |
| Direct `@nki.jit` MLIR verification & `trn2` `LNC=2` `.neff` compilation (`Allocation.LINEAR` / `COLORING`) | **CI Compiled (`nki-compile`)** *(Linux `x86_64` `neuronx-cc 2.29`)* | `scripts/ci/compile_trn2_microkernels.py`, `scripts/ci/verify_neff_artifacts.py` |
| 5-stage POSIX SHM multiprocessing ring (`PosixShmSpscRing`) | **CPU Tested** *(synthetic affine stage step)* | `src/nki_box/kernels/comm/shm_ring.py`, `src/nki_box/runtime/stage_worker.py`, `tests/unit/test_cache_and_runtime.py` |
| RFC 8785 JCS cache keys & local atomic SHA-256 hydrator | **CPU Tested** *(local FS; S3 live pending)* | `src/nki_box/cache/`, `tests/unit/test_cache_and_runtime.py` |
| OpenAI + Anthropic Gateway (`--simulate`), Fail-Closed PII Firewall, Spot FSM & Dashboard | **CPU Tested** *(simulated backend)* | `src/nki_box/gateway/`, `control_plane/src/core/`, `tests/gateway/`, `tests/chaos/`, `scripts/ci/dashboard_smoke.mjs` |
| Runtime config builders & Host RAM simulations (`nxdi_worker.py`, `expert_tiering.py`, `host_kv_offload.py`) | **Scaffold / CPU RAM Simulation** *(not wired to live `torch_neuronx`, NxDI, or PCIe DMA)* | `src/nki_box/runtime/`, `tests/unit/test_cache_and_runtime.py` |
| Extended YAML weight mappers (`14` non-Ergo configs) & AWS IaC (`main.tf`) | **Scaffold** *(synthetic config tests; no live weights / Terraform apply)* | `configs/archetypes/`, `infra/aws/us-east-2/main.tf` |
| Full-model `.neff` compile, `NeuronLink-v3` collectives, `.ntff` profiling & serving benchmarks | **Pending Silicon (Gate 2)** | `tests/silicon_parity/test_gate2_silicon_parity.py`, `docs/GATE2_SILICON_CHECKLIST.md` |

### Kernel Scope Boundaries

- **`_trn2_mxfp4_fused_gemm_kernel`** (`src/nki_box/kernels/mxfp4/trn2_fused_moe_gemm.py`): Supports `bf16` and `fp8` (`nisa.matmul_perf_mode.double_row` over 3D `[k_half, 2, F]`) compute modes, both `DequantMode.LUT256_GATHER` (`nisa.nc_n_gather`) and `DequantMode.SCALAR_ALU_U32` (Vector Engine `uint32` bit-shift ALU), and real `nki.compiler.CompileConfig` allocator selection.
- **`_flash_attn_gqa_split_kv_kernel`** (`src/nki_box/kernels/attn/flash_attn_gqa_split_kv.py`): Implements single-core tiled FlashAttention across K/V blocks (`kv_block_size <= 128`) with online softmax, GQA head-group mapping (`H_q % H_kv == 0`), and `nisa.affine_select` causal masking. Multi-split cross-core Split-KV LSE reduction (`num_kv_splits > 1`) is NOT fused into this single-core SBUF kernel and remains at a downstream reduction-stage / host boundary (implemented in `reference_flash_attn_gqa_split_kv`).
- **`_linear_ssm_decode_kernel`** (`src/nki_box/kernels/ssm/linear_ssm_decode.py`): Implements forward-only single-step Gated DeltaNet recurrent decode using `nisa.nc_transpose`. It is not a full Mamba-2 SSM NKI kernel and has no backward pass.

---

## Two-Stage Gate 1 CI (`ubuntu-latest`, `$0` AWS)

Gate 1 runs two separate Neuron SDK jobs in `.github/workflows/gate1-ci.yml`:

1. **Job 3a (`nki-sim`):** Runs `NKI_SIMULATOR=1 uv run pytest tests/sim -v` to verify numerical parity of every `@nki.jit` kernel and the 1-layer Ergo MXFP4 `.safetensors` vertical slice against NumPy/FP64 references. Tests assert real `nki.Kernel` execution and fail immediately if `NKI_SIMULATOR=1` is set without the NKI SDK (no silent fallback to NumPy).
2. **Job 3b (`nki-compile`):** Runs `scripts/ci/compile_trn2_microkernels.py` + `scripts/ci/verify_neff_artifacts.py` directly on the real `@nki.jit` kernels in `src/nki_box/kernels/` (`--target trn2 --lnc 2`, `CompileConfig(allocation=Allocation.LINEAR / COLORING)`). **Both jobs are mandatory:** `nki.simulate` only checks CPU math semantics; it does not enforce SBUF/PSUM capacity limits and skips the MLIR verifier. Only `nki-compile` exercises NKI MLIR tracing, MLIR verification, BIR allocation, and `neuronx-cc` `.neff` emission with SBUF spill accounting.

---

## Architecture Overview

### Architecture Boundary (Magic Box Ecosystem)

- **`src/nki_box/gateway/` + `dashboard/` (Single-Node ESXi Host Client):** Acts as the AWS Trainium hypervisor node gateway & local 4×4 Torus UI. Exports all four `MagicBoxMesh` Prometheus gauges (`nki_box_inflight_requests`, `nki_box_queue_depth`, `nki_box_kv_cache_utilization`, `nki_box_prefix_cache_hit_rate`) on `GET /metrics`, supports single-pool port binding via `nki-box up --pool <pool_id> --port <port>`, honors `NKI_KERNEL_POLICY` / `NKI_BOX_USE_PATCH=0|1`, and emits `magic-box-mesh/v1` / `magic-box-node/v1` configs via `nki-box export-mesh`.
- **`control_plane/` (Standalone Single-Node AWS Spot Mode):** External Layer 3A Spot lifecycle FSM, Fail-Closed PII Firewall, and Bedrock/OpenRouter Overflow Bridge intended for **standalone single-node AWS Spot deployments operating without `magic-box-mesh`**. When federated into a multi-vendor fleet, `magic-box-mesh` serves as the fleet L7 control plane.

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
| Pool C | `c6(1,2), c7(1,3)` | `24-31` | `TP=1 × DP=8` (or `2×TP=4` / `TP=8`) | none |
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

# 2. Validate modeled 4x4 Torus placement plans and export MagicBoxMesh YAML
uv run nki-box plan configs/stacks/canonical_10_4_2.yaml --strict
uv run nki-box plan configs/stacks/multi_16x1_qwen4.yaml --strict
uv run nki-box export-mesh configs/stacks/canonical_10_4_2.yaml --node-id aws-trn2-01 --tailscale-ip 100.64.30.1

# 3. Start interactive Gate-1 CPU dry-run (OpenAI/Anthropic SSE + Dashboard at http://127.0.0.1:8000/)
uv run nki-box up configs/stacks/canonical_10_4_2.yaml --simulate
# Or bind an individual pool slice for MagicBoxMesh per-slice scraping:
uv run nki-box up configs/stacks/canonical_10_4_2.yaml --simulate --pool pool_c --port 8002

# 4. Run unit/oracle tests and static hygiene checks (any OS)
uv run pytest tests/unit tests/gateway tests/sim
uv run python scripts/ci/check_spdx.py
uv run python scripts/ci/check_clean_room.py
uv run python scripts/ci/anti_mockup_check.py

# 5. On Linux x86_64 with AWS Neuron SDK installed (requirements-neuron-linux-x86_64.txt):
NKI_SIMULATOR=1 uv run pytest tests/unit tests/sim -v
uv run python scripts/ci/compile_trn2_microkernels.py && uv run python scripts/ci/verify_neff_artifacts.py
```

Observed output from `uv run nki-box plan configs/stacks/canonical_10_4_2.yaml --strict`:

```text
NKI Magic Box Plan: canonical-10-4-2-production (trn2.48xlarge, trn2)

  Slice                  Pool     Model             TP×PP×DP   Visible LNCs   Share   HBM GiB   Transport
 ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  pool_a_snake_pp5_tp8   pool_a   ergo-1.1t-mxfp4   8×5×1      16-23,32-63    62.5%     960.0   posix_shm_stage_workers
  pool_b_row0_tp16       pool_b   qwen2.5-72b-fp8   16×1×1     0-15           25.0%     384.0   none
  pool_c_row1e_tp1_dp8   pool_c   bge-m3-bf16       1×1×8      24-31          12.5%     192.0   none

Placement Invariants

  Invariant          Status
 ───────────────────────────
  I1_pow2_groups     PASS
  I2_torus_strides   PASS
  I3_disjoint        PASS
  I4_1hop_p2p        PASS
  HBM_fit            PASS
```

---

## Known Limitations & Gate 2 Silicon Plan

The following items cannot be validated without physical `trn2.48xlarge` hardware and are tracked in [docs/GATE2_SILICON_CHECKLIST.md](docs/GATE2_SILICON_CHECKLIST.md) and [docs/ISSUE_1_GATE2_TRACKING.md](docs/ISSUE_1_GATE2_TRACKING.md) pending AWS Service Quota `L-6B0D517C` (`us-east-2`):

- **Runtime integration (`src/nki_box/runtime/`):** `nxdi_worker.py`, `expert_tiering.py`, and `host_kv_offload.py` are currently configuration builders and host CPU RAM simulations; they are not wired to live `torch_neuronx`, NxDI execution, or PCIe DMA transfers yet.
- **`mxfp4_moe` hardware overlap on `trn2` silicon:** Analytical SBUF footprint (`4.625 MiB / 28 MiB`) and Gate 1 `nki-sim`/`nki-compile` run on CPU, but DMA / GpSimd / TensorE hardware overlap and `.ntff` profile traces are unmeasured.
- **Full-model `neuronx-cc` compile latency & static bucketing:** Gate 1 compiles individual `@nki.jit` kernels; full 64-layer MoE compile times and `(batch, seq_len)` bucket grids remain unmeasured.
- **Physical `PP=5 × TP=8` collectives & serving metrics:** Modeled 1-hop Snake rank alignment (`[c15, c14]` and `[c11, c10]` on Stages 3–4), `ncc.collective_permute` latency, `tok/s`, `TTFT`, `TPOT`, `$/1M tokens`, and live EC2 IMDSv2 2-minute drain metrics have not been measured on silicon.

---

## Repository Layout, Roadmap & License

```text
src/nki_box/       # contracts, planner, archetypes, kernels, runtime, cache, host_hub, gateway, cli
control_plane/     # Layer 3A external Spot FSM, PII filter, overflow adapters, ECS/CF manifests
configs/           # hardware profiles, stack YAMLs, archetype YAML mappers
dashboard/         # React 19 / Vite 8 / TypeScript 7 static SPA
infra/aws/         # us-east-2 Terraform scaffold (Zero-SSH SSM, S3 VPC Endpoint, 4h kill-switch)
scripts/ci/        # SPDX, clean-room, anti-mockup, real @nki.jit trn2 compile & NEFF verification
tests/             # unit, sim (NKI 0.8.1 + Ergo vertical slice), gateway, chaos, silicon_parity
docs/              # GATE2_SILICON_CHECKLIST.md, ISSUE_1_GATE2_TRACKING.md, ROADMAP.md
```

- **Experimental tracks, runtime roadmap & QLoRA milestone:** see [docs/ROADMAP.md](docs/ROADMAP.md).
- **Release history:** [CHANGELOG.md](CHANGELOG.md).

---

## Magic Box GPU Hypervisor Ecosystem

`nki-magic-box` is the AWS Trainium hypervisor node and local Host Client in the **Magic Box** clean-room inference infrastructure stack:

| Repository | Layer / Target Accelerator | Core Stack |
| :--- | :--- | :--- |
| [**`magic-box-mesh`**](https://github.com/vantbhp/magic-box-mesh) | **Multi-Vendor Bare-Metal Fleet Control Plane** | Static Go (`CGO_ENABLED=0`) L7 OpenAI/Anthropic Proxy + KV Prefix Scorer + Zombie-GPU TBT Breaker + Surgical Canary + Tailscale/SSH/Compose Emitter |
| [**`cuda-magic-box`**](https://github.com/vantbhp/cuda-magic-box) | NVIDIA Hopper (`H100` / `H100 NVL` / `H200`, `sm_90a`) & Blackwell (`B200` `sm_100a` / `B300` `sm_103a`) | SGLang + FlashInfer + TRT-LLM + DeepGEMM + MIG / MPS / MPS-on-MIG |
| [**`rocm-magic-box`**](https://github.com/vantbhp/rocm-magic-box) | AMD Instinct `MI300X` / `MI325X` (`gfx942`) & `MI350X` / `MI355X` (`gfx950`) | SGLang + AITER + HIP + XCD (`SPX`/`DPX`/`QPX`/`CPX`) |
| [**`nki-magic-box`**](https://github.com/vantbhp/nki-magic-box) *(this repo)* | **AWS Trainium (`trn1` / `trn2` / `trn3`)** | NKI `0.8.1` + 4×4 2D Torus Planner + `neuronx-cc` `.neff` CI + Single-Node Gateway & Torus Dashboard |
| [**`tpu-magic-box`**](https://github.com/vantbhp/tpu-magic-box) | Google Cloud TPU | JAX / Pallas Backend |

---

## License, Trademark & Independent Project Disclaimer

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).

- **Trademark Notice:** Amazon Web Services, AWS, AWS Trainium, AWS Neuron, NeuronCore, NeuronLink, Amazon Bedrock, Amazon EC2, Amazon S3, and Elastic Fabric Adapter (EFA) are trademarks of Amazon.com, Inc. or its affiliates. NVIDIA, CUDA, Hopper, Blackwell, NVLink, NVSwitch, and NCCL are trademarks and/or registered trademarks of NVIDIA Corporation. AMD, Instinct, ROCm, CDNA, Infinity Fabric, and RCCL are trademarks of Advanced Micro Devices, Inc. Google, Google Cloud, Cloud TPU, and JAX are trademarks of Google LLC. Tailscale and Tailnet are trademarks of Tailscale Inc. Docker is a trademark of Docker, Inc. Prometheus is a trademark of The Linux Foundation / CNCF. VMware and ESXi are trademarks of Broadcom Inc. / VMware LLC, referenced solely as a descriptive architectural analogy for accelerator virtualization. OpenAI and Anthropic are trademarks of their respective owners, referenced solely to identify public HTTP inference API wire compatibility.
- **Independent Project Disclaimer:** `nki-magic-box` is an independent, clean-room open-source project maintained by the `nki-magic-box` contributors and is **not affiliated with, endorsed by, sponsored by, or certified by Amazon.com, Inc. / AWS, NVIDIA Corporation, Advanced Micro Devices, Inc., Google LLC, Tailscale Inc., Docker, Inc., The Linux Foundation / CNCF, or Broadcom Inc. / VMware LLC.**
