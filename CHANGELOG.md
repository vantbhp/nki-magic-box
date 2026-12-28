# Changelog

All notable changes to `nki-magic-box` are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and Semantic Versioning.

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
