# Changelog

All notable changes to `nki-magic-box` are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and Semantic Versioning.

## [v0.1.2-gate1] - 2026-12-31

Closes the `magic-box-mesh` telemetry & schema wire contract, hardens Gateway authentication and memory bounds, enforces fail-closed silicon execution, fixes AWS Gate-2 `trn2.48xlarge` Spot/Terraform blockers, hardens NKI kernels for Trainium2 hardware limits, adds `nki-box export-mesh` and `--pool` CLI options, and pins ECS supply-chain artifacts.

### Added
- **MagicBoxMesh Prometheus Contract (`src/nki_box/gateway/metrics.py`, `src/nki_box/gateway/app.py`):**
  - Exported all four required `nki_gateway_prometheus` gauges on `GET /metrics` initialized at `0.0` for every configured pool/model/slice on startup and updated live from `MicroBatchPipelineScheduler` and bounded per-pool prefix cache tracking: `nki_box_inflight_requests`, `nki_box_queue_depth`, `nki_box_kv_cache_utilization` (`[0.0, 1.0]`), and `nki_box_prefix_cache_hit_rate` (`[0.0, 1.0]`) with bounded labels `(model_name, pool_id, slice_id)`.
- **`nki-box export-mesh` & Per-Pool Serving (`src/nki_box/planner/mesh_export.py`, `src/nki_box/cli/main.py`):**
  - Added `nki-box export-mesh <stack.yaml> [--node-id] [--tailscale-ip] [--cost-tier] [--output] [--fragment]` emitting schema-compliant standalone `apiVersion: magic-box-mesh/v1` (`MeshConfig`) or `schema_version: magic-box-node/v1` fragments matching `MagicBoxMesh` hardware catalog SKUs (`trn1.2xlarge`/`trn2.48xlarge`/`trn3.48xlarge`).
  - Added `--pool <pool_id>` to `nki-box up` / `launch` so individual pool slices can bind dedicated ports (`:8000`/`:8001`/`:8002`) while preserving exact Torus LNC assignments.
  - Added env-var support for `NKI_KERNEL_POLICY` and alias `NKI_BOX_USE_PATCH=0|1` (`fallback_only` | `nki_first`) when `--kernel-policy` is omitted.
- **Comprehensive Regression Suite (`tests/gateway/test_v012_gate1_regressions.py`):**
  - Added 19 regression tests covering all 4 `nki_box_*` gauges, `NKI_BOX_API_KEY`, `/internal/drain` auth & fail-closed remote blocking, duplicate `X-Request-Id` concurrency, `_prefill_queue` non-leak, `mode="silicon"` fail-closed guard, `pool_c` `tp=1, dp=8`, kernel `240.0` clamp & divisibility guards, `export-mesh` across all 5 stacks + `trn1`/`trn3`, and AWS infra/supply-chain checks.

### Fixed
- **Gateway Security, DoS & Memory Safety (`src/nki_box/gateway/app.py`, `src/nki_box/host_hub/pipeline_scheduler.py`):**
  - Enforced constant-time (`hmac.compare_digest`) `NKI_BOX_API_KEY` verification via `Authorization: Bearer` or `x-api-key` on `/v1/*` inference endpoints when configured (`401` on mismatch; open only when unset for local dev).
  - Protected `POST /internal/drain` with HMAC-SHA256 (`X-NKI-Timestamp` + `X-NKI-Signature` with anti-replay), `X-Internal-Token`, or `Authorization: Bearer` when tokens are configured, and fail-closed `403` for non-loopback requests when no internal token is set.
  - Deduplicated concurrent identical client `X-Request-Id` headers internally (`<id>::<uuid>`) before `scheduler.admit()` while preserving `X-NKI-Request-Id` on responses.
  - Pruned completed/stale tickets from `MicroBatchPipelineScheduler._prefill_queue` inside `complete()` to eliminate unbounded memory growth.
- **Fail-Closed Silicon Mode, Telemetry & Planner (`app.py`, `telemetry_routes.py`, `agent/neuron_telemetry.py`, `planner/solver.py`, `planner/invariants.py`):**
  - Made `create_gateway_app(..., mode="silicon")` fail closed (`RuntimeError`) when `backend_runner is None` instead of silently falling back to `DeterministicSimRunner`; wired `NeuronTelemetryCollector.collect` into `chip_telemetry_provider`.
  - Derived `hbm_total_gib`, `vcpus_total`, `ddr5_total_gib`, `lncs_per_chip`, and torus columns dynamically from the active `HardwareProfile` instead of hardcoded `trn2.48xlarge` constants (`96.0` / `192` / `2048.0`).
  - Fixed `solve_stack()` so `CANONICAL_10_4_2` `pool_c` (`chips: 2, tp: 1, dp: 8`) preserves `tp=1, dp=8` across 8 LNCs (`24-31`) instead of being overwritten to `tp=8, dp=1`.
- **Gate-2 AWS Spot & Terraform Blockers (`infra/aws/us-east-2/nki-spot-watcher.service`, `scripts/ops/launch_gate2_spot.sh`, `infra/aws/us-east-2/main.tf`):**
  - Fixed `NKI_GATEWAY_DRAIN_URL` in `nki-spot-watcher.service` from `/v1/internal/spot/drain` to `/internal/drain` with optional `X-Internal-Token` header.
  - Added `{Key=Project,Value=nki-magic-box}` tag to `scripts/ops/launch_gate2_spot.sh` so the 4h15m IAM terminator role matches `aws:ResourceTag/Project`.
  - Added VPC DNS (`UDP/TCP 53`), NTP (`UDP 123`), and apt (`TCP 80`) egress rules plus `aws_cloudwatch_log_resource_policy` permitting `events.amazonaws.com` to deliver Spot ITN logs to CloudWatch.
- **NKI Kernel Silicon Safety & Gate-2 Parity (`fused_rmsnorm_quant.py`, `trn2_fused_moe_gemm.py`, `flash_attn_gqa_split_kv.py`, `docs/GATE2_SILICON_CHECKLIST.md`, `tests/silicon_parity/test_gate2_silicon_parity.py`):**
  - Updated `fused_rmsnorm_quant` FP8 dynamic scaling from `448.0` to Trainium2 hardware ceiling `TRN2_FP8_E4M3_MAX = 240.0` with explicit `[-240.0, 240.0]` clamp prior to `nl.float8_e4m3` cast.
  - Added explicit tile-divisibility guards (`ValueError`) in `trn2_fused_moe_gemm.py`, `fused_rmsnorm_quant.py`, and `flash_attn_gqa_split_kv.py` to prevent silent truncation.
  - Added `maximum(l_running, 1e-12)` clamp before `nisa.reciprocal` in `flash_attn_gqa_split_kv.py` to avoid `0 * Inf = NaN` on fully masked rows.
  - Corrected `docs/GATE2_SILICON_CHECKLIST.md` benchmark flags (`--gateway-url`, `--model`, `--concurrencies`) and `.neff` trace path (`trn2_mxfp4_fused_gemm_bf16_trn2_lnc2_linear.neff`); separated CPU reference math from real `@pytest.mark.silicon` `@nki.jit` parity tests in `tests/silicon_parity/test_gate2_silicon_parity.py`.
- **Supply-Chain, Cache Key Defaults & Ecosystem Hygiene (`control_plane/deploy/aws_ecs/`, `key_builder.py`, `pyproject.toml`, `dashboard/package.json`, `README.md`):**
  - Pinned `control_plane/deploy/aws_ecs/Dockerfile` to `python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d` with exact `uv.lock`-matched package versions, and pinned `ecs_task_def.json` image tag to `:v0.1.2-gate1`.
  - Updated `NeffCacheDescriptor` compiler/SDK defaults to probe installed `neuronx-cc` / `nki` metadata (defaulting to `2.29.0` / `0.8.1`).
  - Synced version to `0.1.2` across `pyproject.toml`, `src/nki_box/__init__.py`, `src/nki_box/gateway/app.py`, `control_plane/src/core/router.py`, `dashboard/package.json`, and `uv.lock`; updated `README.md` with the 4-repo Magic Box Ecosystem table, architecture boundary, and Trademark Notice.

### Verified (Local Gate 1 CPU Suite — `$0` AWS Spend)
- `uv lock --check`: PASS (`54` packages resolved).
- `uv run pytest -q`: `128 passed, 17 skipped` (17 hardware/NKI-SDK-gated skips on macOS CPU host).
- `uv run ruff check src/ control_plane/ scripts/ tests/`: PASS (`0` errors).
- `uv run mypy --strict src/ control_plane/ scripts/ tests/silicon_parity/`: PASS (`93` source files, `0` issues).
- Hygiene & security: `anti_mockup_check.py` (`0` violations), `check_spdx.py` (`136/136` PASS), `check_clean_room.py` (`0` violations), `gitleaks` (`0` leaks), `dashboard` TypeScript typecheck PASS.

## [v0.1.1-gate1] - 2026-12-28

Eliminates synthetic CI micro-graph compilation, compiles all real `@nki.jit` kernels directly to `trn2` `LNC=2` `.neff` artifacts, splits Gate 1 CI into explicit `nki-sim` and `nki-compile` stages, fixes real NKI kernel gaps, and adds a 1-layer `Amazon-FMR/Ergo` MXFP4 `.safetensors` vertical slice executed through `nki.simulate`.

### Changed
- **Direct Real `@nki.jit` Compilation & 2-Stage Gate 1 CI (`scripts/ci/compile_trn2_microkernels.py`, `scripts/ci/verify_neff_artifacts.py`, `.github/workflows/gate1-ci.yml`):**
  - Removed synthetic `build_stablehlo_mlir()` and fake `--optlevel` allocator flag mapping.
  - Compiles all 4 real `@nki.jit` kernel modules (6 kernel specs × 2 real `nki.compiler.CompileConfig` allocators `Allocation.LINEAR` / `Allocation.COLORING` = **12 `.neff` artifacts**) through NKI frontend tracing → MLIR verifier → BIR lowering → `neuronx-cc 2.29` (`--target trn2 --lnc 2`).
  - Parses SBUF spill fail-closed directly from `log-neuron-cc.txt` (`[OOMChecker] ... anticipated spills from SB` and `[BackendDriver] Peak scratchpad usage`).
  - Split GitHub Actions CI into explicit `3a. NKI CPU Simulation (nki.simulate)` (`NKI_SIMULATOR=1`, refusing silent skip/NumPy fallback) and `3b. NKI Real Kernel Compile (trn2 LNC=2 .neff)`.
- **Real NKI Kernel Fixes (`src/nki_box/kernels/`):**
  - `mxfp4/trn2_fused_moe_gemm.py`: removed discarded config parameters (`_ = dequant_mode`, `_ = build_compile_config`); wired both `LUT256_GATHER` and `SCALAR_ALU_U32` dequant paths, real `CompileConfig` allocator selection, PSUM accumulation (`accumulate=(k_idx > 0)`), and fused `nisa.tensor_scalar` dynamic FP8 scaling (`TRN2_FP8_E4M3_MAX = 240.0`) + `f32 -> f8E4M3` cast (reducing `fp8_double_row` `.neff` from `60,950 B` to `14,662 B`).
  - `attn/flash_attn_gqa_split_kv.py`: upgraded `@nki.jit` kernel to tiled multi-head GQA FlashAttention over K/V blocks with causal mask (`nisa.affine_select`) and explicit documentation of cross-core Split-KV reduction boundary.
  - `ssm/linear_ssm_decode.py`: corrected docstring (`nisa.dma_transpose` → `nisa.nc_transpose`) and clarified forward-only single-step Gated DeltaNet decode scope.
  - `nkilib_adapter.py`: hardened `importlib.util.find_spec` against missing intermediate namespaces when `nkilib` is partially present.
- **Anti-Mockup Guardrails & Honest Scope Documentation (`scripts/ci/anti_mockup_check.py`, `README.md`, `docs/ROADMAP.md`):**
  - `anti_mockup_check.py` now fails CI on synthetic StableHLO generation / fake `--optlevel` allocator mapping in CI compile scripts or discarded kernel config parameters (`_ = dequant_mode`, `_ = build_compile_config`).
  - Documented explicitly that `src/nki_box/runtime/` (`nxdi_worker.py`, `expert_tiering.py`, `host_kv_offload.py`) are config builders and CPU RAM simulations, repository scope is currently inference/serving only (`0` backward kernels / `0` training loop), and single-node Spot QLoRA for `Amazon-FMR/Ergo` MXFP4 (`626 GB` base) + BF16 LoRA + S3 checkpointing is tracked as a separate milestone.

### Added
- **End-to-End 1-Layer `Amazon-FMR/Ergo` MXFP4 `.safetensors` Vertical Slice (`src/nki_box/archetypes/yaml_mapper.py`, `tests/sim/test_ergo_layer_vertical_slice.py`):**
  - Writes and loads a real `.safetensors` checkpoint matching the `configs/archetypes/ergo_1_1t_mxfp4.yaml` schema (`0` unmapped keys) through `load_safetensors_mapped()`, then runs a full decode layer (`fused_rmsnorm_quant` → `flash_attn_gqa_split_kv` → `trn2_fused_moe_gemm`) strictly via `nki.simulate` in both `bf16` and `fp8` modes (`max_abs <= 0.000392`, `rel_l2 <= 0.000208` vs quantization-matched reference).

### Verified (Gate 1 Linux `x86_64` CI — `$0` AWS Spend)
- `3a. NKI CPU Simulation (nki.simulate)`: `30 passed` (`NKI_SIMULATOR=1`, `0` skipped, `0` silent NumPy fallback).
- `3b. NKI Real Kernel Compile (trn2 LNC=2 .neff)`: `12/12` real `@nki.jit` `.neff` artifacts compiled (`NeuronX Compiler 2.29.40821.0+49bd17bc`, `nki 0.8.1+48175565016.gc1567cff`), `0` violations, `0 B` SBUF spill verified from `log-neuron-cc.txt`.
- Static & clean-room gates: Ruff, Mypy strict, Gitleaks, SPDX (`134/134`), Clean-Room (`0` violations), Anti-Mockup (`0` violations).

## [v0.1.0-gate1] - 2026-12-28

Initial clean-room Apache-2.0 Gate 1 release validated on CPU-only Linux `x86_64` CI (`$0` AWS spend), prepared for AWS Service Quota `L-6B0D517C` (`trn2.48xlarge` Spot in `us-east-2`) and AWS Solutions Architect / Neuron review.

### Added
- **Modeled 4×4 2D Torus Topology Planner (`src/nki_box/planner/`):**
  - 5-invariant placement verifier (`I1_pow2_groups`, `I2_torus_strides`, `I3_disjoint`, `I4_1hop_p2p`, `HBM_fit`) across 7 presets, Min-Max DP layer balancing, and analytical HBM/KV headroom calculations.
  - Locked `CANONICAL_10_4_2` modeled 1-hop Snake (`[c4,c5] -> [c8,c9] -> [c12,c13] -> [c15,c14] -> [c11,c10]` with `c12->c15` wrap, Pool B `0-15`, Pool C `24-31`) with contiguous `NEURON_RT_VISIBLE_CORES` per stage and unit tests rejecting 2-hop diagonal jumps (`tests/unit/test_torus_invariants.py`).
- **5 NKI `0.8.1` Primitive Kernels & CPU Oracles (`src/nki_box/kernels/`):**
  - `mxfp4` (OCP MX v1.0 bit-exact codec + Dual-256 LUT `nisa.nc_n_gather` + ping-pong DMA + `nc_matmul`), `attn` (GQA Split-KV + MLA absorption), `ssm` (Gated DeltaNet `C=128` WY chunkwise/recurrent + Mamba-2 SSD), `norm_quant` (in-SBUF RMSNorm + dynamic FP8), and `comm` (`ncc.collective_permute` static mailboxes + POSIX SHM SPSC ring).
- **Interactive Gate-1 CPU Dry-Run (`nki-box up <stack.yaml> --simulate`):**
  - Single-port FastAPI server serving OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` (JSON + SSE streaming), `/health`, `/v1/topology`, `/v1/telemetry`, and the compiled React 19 / Vite 8 Dashboard at `/` (with clean HTML fallback if `dashboard/dist` is not built).
  - Explicit `[SIMULATION / GATE-1 CPU DRY-RUN]` tagging on headers, streamed content, and UI banner; all unmeasured hardware metrics remain `null`.
- **Runtime, Cache, Control Plane & IaC Scaffolds (`src/nki_box/runtime/`, `src/nki_box/cache/`, `control_plane/`, `infra/aws/us-east-2/`):**
  - 5-stage OS multiprocessing POSIX SHM harness (synthetic affine stage step), RFC 8785 JCS cache key builder and local atomic SHA-256 hydrator, Fail-Closed PII filter, 6-state Spot FSM + chaos tests, and `us-east-2` Zero-SSH Terraform scaffold.
- **Review & Gate 2 Documentation:**
  - Technical English [`README.md`](README.md) with Verification Matrix, Mermaid diagram, `CANONICAL_10_4_2` coordinate table, real `nki-box plan --strict` output, and live Dashboard screenshot (`docs/assets/dashboard-preview.png`).
  - [`docs/GATE2_SILICON_CHECKLIST.md`](docs/GATE2_SILICON_CHECKLIST.md) (sequential silicon runbook + 3 technical questions for AWS Neuron), [`docs/ISSUE_1_GATE2_TRACKING.md`](docs/ISSUE_1_GATE2_TRACKING.md), and [`docs/ROADMAP.md`](docs/ROADMAP.md).

### Verified (Gate 1 CI & Security)
- Canonical SPDX `Apache License 2.0` detected by GitHub API (`apache-2.0`); `0` `vllm-neuron` references; `0` stub/mockup violations; `0` leaked secrets (`gitleaks/gitleaks-action@v3`).
- `nki 0.8.1` CPU Simulation (`nki.simulate`, `nki.multi_rank_simulate`): 5/5 PASS.
- `neuronx-cc 2.29.40821.0` (`--target trn2 --lnc 2`, `linear` + `coloring` allocators): 6/6 bounded `.neff` micro-graphs compiled with `0 B` SBUF spill.
- Patched Dec 2026 dependencies: `Node v24.24.0`, `Vite 8.4.6`, `TypeScript 7.1.2`, `React 19.3.1`, 100% `node24` Actions, `npm audit`: `0 vulnerabilities`, `pip-audit` on `uv.lock`: `0 vulnerabilities`.

### Pending Silicon (Gate 2)
- Full-model `.neff` compilation, on-silicon numerical parity (`tests/silicon_parity/`), `NeuronLink-v3` collectives, `neuron-explorer` `.ntff` profiling, serving `tok/s`/`TTFT`/`TPOT`/`$/1M tokens`, and live EC2 Spot 2-minute ITN failover are unverified until physical `trn2.48xlarge` access is granted.
