# Changelog

All notable changes to `nki-magic-box` are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and Semantic Versioning.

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
