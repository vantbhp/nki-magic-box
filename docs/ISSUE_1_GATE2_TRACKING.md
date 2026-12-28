# [Gate 2] Physical `trn2.48xlarge` Silicon Validation & AWS Neuron Review Tracking (`L-6B0D517C`)

## Context & Objective

**NKI Magic Box (`v0.1.0-gate1`)** has completed 100% of **Gate 1 (`$0` CPU-only & Linux `x86_64` CI)** verification — including clean-room `Apache-2.0` licensing, formal 5-invariant `4×4` 2D Torus placement verification, 5/5 real `nki.simulate` + `nki.multi_rank_simulate` passes on `nki 0.8.1`, and 6/6 `neuronx-cc 2.29` `--target trn2 --lnc 2` `.neff` compilations with `0 B` SBUF spill.

This pinned issue tracks **Gate 2 physical silicon bring-up** on AWS `trn2.48xlarge` Spot (`us-east-2`, AWS Service Quota **`L-6B0D517C`**, target `384 vCPU` = `2× trn2.48xlarge`, interim `192 vCPU` = `1× trn2.48xlarge`) and serves as the open collaboration thread for **AWS Solutions Architects & the AWS Neuron team**.

> **Zero Fabricated Metrics Commitment:** No `trn2` silicon throughput (`tok/s`), `TTFT`, `TPOT`, `.ntff` trace, or `$/1M tokens` numbers are claimed prior to execution on physical hardware. Every Gate 2 checkbox below will be closed only with reproducible command output, JSON benchmark artifacts, and `.ntff` summaries attached to this issue.

---

## Priority Golden Paths

- [ ] **Golden Path 1 (Flagship Multi-Tenant 4×4 Torus):** `Amazon-FMR/Ergo` (`1.1T` MoE, `MXFP4`) on `CANONICAL_10_4_2` (`PP=5 × TP=8` 1-hop Snake, `NEURON_RT_VISIBLE_CORES` contiguous per stage) + Pool B (`TP=16`) + Pool C (`2` chips) on `1× trn2.48xlarge`.
- [ ] **Golden Path 2 (Single-Chip & 16×1 High-Density DP):** Single-chip `Qwen/Qwen4-35B-A3B` FP8 / `BGE-M3` on `DEV_SINGLE_CHIP_TRN1`/`TRN2` and `HIGH_THROUGHPUT_16X1_DP` (`16×1` on `trn2.48xlarge`).

---

## Gate 2 Verification Checklist (Full Runbook: [`docs/GATE2_SILICON_CHECKLIST.md`](docs/GATE2_SILICON_CHECKLIST.md))

- [ ] **2.1 Quota & Host Readiness:** `L-6B0D517C` approved in `us-east-2`; `neuron-ls` confirms 16 devices / 64 LNCs (`LNC=2`); `nki-box doctor --json` passes with `$0` S3 VPC Gateway Endpoint verified.
- [ ] **2.2 Weight Hydration Benchmark:** Measure `s5cmd` hydration speed (`GiB/s`) for `Qwen4-35B-A3B` and `Amazon-FMR/Ergo` MXFP4 (`~626 GB`) onto NVMe/DDR5.
- [ ] **2.3 Silicon Numerical Parity:** Run `uv run pytest -m gate2_trn2 tests/silicon_parity/ -v` across all 5 NKI primitives (`mxfp4_moe`, `flash_attn_gqa_split_kv`, `linear_ssm_decode`, `fused_rmsnorm_quant`, `nki_comm_p2p`).
- [ ] **2.4 `.neff` Compile & S3 JCS Cache:** Measure cold compile vs warm S3 `.neff` restart latency across `linear` and `coloring` allocators (`nki.compiler.CompileConfig`).
- [ ] **2.5 `neuron-explorer` `.ntff` Profiling:** Verify `0 B` SBUF spill, TensorE MFU %, DMA ↔ GpSimd ↔ TensorE overlap on `mxfp4_moe`, and compare Phase 1 POSIX SHM vs Phase 2 `nki_comm` 1-hop P2P latency.
- [ ] **2.6 Serving Benchmarks:** Publish raw JSON + summary tables (`TTFT` P50/P90, `TPOT` P50/P90, `tok/s/user`, `tok/s/chip`, real `$/1M tokens`) for Golden Path 1 and Golden Path 2.
- [ ] **2.7 Spot 2-Minute ITN Chaos Test:** Validate `POST /internal/drain` → `/readyz` HTTP `503` → `0` dropped SSE streams → Layer 3A Bedrock/OpenRouter overflow with Fail-Closed PII Firewall → replacement switchback.

---

## Open Technical Questions for AWS Neuron / SA Reviewers

Full context and numbers live in [`docs/GATE2_SILICON_CHECKLIST.md`](docs/GATE2_SILICON_CHECKLIST.md#open-technical-questions-for-aws-neuron-team):

1. **`mxfp4_moe` SBUF Tiling (`4.625 MiB / 28 MiB`) on `trn2`:** Under NKI `0.8.1` `Allocation.LINEAR` vs `Allocation.COLORING`, does Dual-256 LUT `nisa.nc_n_gather` (GpSimd) overlap cleanly with HBM3e DMA + `double_row` FP8 `nc_matmul` on `K=8192, N=2048` MoE tiles, or is `uint32` Vector-Engine bit-shift decoding preferable at decode `B <= 16`?
2. **`neuronx-cc 2.29` Static Bucketing (Cold Compile ~47 min → `< 5 min`):** Recommended minimal `(batch, seq_len)` bucket grid + shared middle-stage `.neff` reuse across `PP=5` stages with `is_block_kv_layout=True` (`pa_block_size=32`) and `--enable-fast-loading-neuron-binaries`.
3. **Contiguous `NEURON_RT_VISIBLE_CORES` + Inverted Rank Order on 1-Hop Snake Stages 3–4:** Any runtime communicator caveats when transitioning from Phase 1 (5 POSIX SHM processes) to Phase 2 (`ncc.collective_permute` across `40` LNCs) with Stage 3 (`[c15, c14]`, `56-63`) and Stage 4 (`[c11, c10]`, `40-47`) preserving 1-hop alignment (`c12→c15 wrap_west d=1`).

Feedback, architecture reviews, and compiler guidance from AWS SA / Neuron engineers are welcome in the comments below.
