# Clean-Room Provenance & Architectural Study Log

This file records every public specification, approved upstream Apache-2.0 / MIT-0 dependency, and external architectural lesson studied during the clean-room engineering of `nki-magic-box`.

## 1. Clean-Room Boundary Policy
- **Zero code copied or forked** from `Covex-Code/covex-neuron` or `vllm-project/vllm-neuron`.
- Every source file in `src/`, `control_plane/`, `dashboard/`, `scripts/`, `tests/`, and `infra/` is authored clean-room under `SPDX-License-Identifier: Apache-2.0`.
- Automated enforcement runs on every commit via `scripts/ci/check_spdx.py`, `scripts/ci/check_clean_room.py`, `scripts/ci/anti_mockup_check.py`, and `gitleaks`.

## 2. Approved Upstream Specifications & Permissive Dependencies
| Resource | License | Role in `nki-magic-box` |
| :--- | :--- | :--- |
| AWS Neuron SDK / NKI (`nki`, `neuronx-cc`, `LNC=2`) public docs | AWS SDK / Public Docs | Target ISA (`NeuronCore-v2/v3/v4`), CPU simulator (`nki.simulate`, `nki.multi_rank_simulate`), collectives (`nki.collectives`) |
| `aws-neuron/neuronx-distributed-inference` (`NxDI`) | Apache-2.0 | Static graph distributed execution substrate |
| `aws-neuron/nki-library` (`nkilib`) | Apache-2.0 | Optional standard CTE/TKG attention & blockwise MoE primitives |
| `aws-neuron/nki-samples` | MIT-0 | Public ISA usage idioms & double-buffering patterns |
| OCP Microscaling Formats (MX) v1.0 Specification | Open Spec | Bit-exact E2M1 (4-bit) and E8M0 (8-bit block-32) math definitions |

## 3. Public Architectural Lessons Studied (Zero Code Reuse)
- **From public `Covex-Code/covex-neuron` discussions & benchmarks (`benchmarks/reference_baselines.json`):**
  - *Lesson 1 (Sharding `Amazon-FMR/Ergo`):* `64` Q heads, `8` KV heads, `256` routed + `1` shared expert divide cleanly across `TP=8` (`1` KV head/LNC, `0×` KV duplication) and `TP=64`.
  - *Lesson 2 (Issue `#29` MXFP4 bottleneck):* Naive MXFP4 dequantization on `trn2` (`NeuronCore-v3`, which lacks `trn3`'s hardware `nc_matmul_mx`) incurs `~3×` slowdown per expert → motivated our clean-room N-Pair Nibble Pre-Pack + SBUF Dual-256 LUT / `uint32` ALU + DMA double-buffering kernel (`src/nki_box/kernels/mxfp4/`).
  - *Lesson 3 (FP8 Split KV & Host RAM KV Offload):* Storing KV cache in FP8 and offloading long-context prefix blocks to `trn2.48xlarge`'s `2 TB` Host DDR5 unlocks multi-tenant density and 1M context headroom.
  - *Lesson 4 (Avoid per-model hand-coded directories):* Maintaining >130 custom model folders leads to model-specific kernel regressions (e.g., `Qwen3-32B`) → motivated our 5 Archetypes × 5 Shared NKI Primitives design.
- **From public `vllm-project/vllm-neuron` documentation:**
  - Confirmed `PP > 1` is unsupported due to static `.neff` vs dynamic continuous batching constraints → motivated dropping `vllm-neuron` completely and building our Custom Multi-Stage Runtime (`NxDI + NKI + nki_comm`) with `M >= 5` micro-batching and Chunked Prefill.
