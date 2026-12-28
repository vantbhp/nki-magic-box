# Experimental Tracks & Roadmap

This document tracks scaffolds, extended model configs, runtime simulation boundaries, and future hardware/training tracks that are **not** claimed as production-verified in `v0.1.1-gate1`.

> **Current Repository Scope:** `nki-magic-box` is currently an **Inference & Serving** stack only. It contains **zero NKI backward kernels** and **no training loop**. Any fine-tuning / QLoRA work is tracked as an independent future milestone below.

---

## 1. Runtime Modules (`src/nki_box/runtime/` — Config Builders & CPU RAM Simulations Only)

The runtime modules currently implemented in `src/nki_box/runtime/` are **configuration builders and host CPU RAM simulations**; none of them are wired to live `torch_neuronx`, AWS NxDI execution, or PCIe HBM3e ↔ DDR5 DMA transfers yet:

- **`nxdi_worker.py`:** Pure-Python Pydantic `NxdiNeuronConfig` / `to_nxdi_kwargs()` builder and analytical `compute_pa_num_blocks()` calculator (no live `neuronx_distributed_inference` runtime execution).
- **`host_kv_offload.py`:** In-memory host RAM LRU cache (`HostRamKvOffloader`) with chained SHA-256 `pa_block_size=32` prefix keys and `HostConditionalTableOffloader` (modeled for sparse conditional tables such as 196B Engram and 20.5B PLE). PCIe HBM3e ↔ DDR5 DMA hooks are scheduled after Gate 2 silicon bring-up.
- **`expert_tiering.py`:** CPU EWMA routing histogram + hysteresis swap planner (`ExpertTieringManager`). Async expert prefetch over PCIe is Gate 3 scope.

---

## 2. Extended Model Archetype YAML Mappers (Scaffold — Unverified Against Real Weights)

All 15 YAML mappers under `configs/archetypes/` are schema-tested against synthetic Hugging Face `config.json` fixtures (`tests/unit/test_archetype_mapper.py`). Only `ergo_1_1t_mxfp4.yaml` currently has an end-to-end scaled `.safetensors` vertical slice test (`tests/sim/test_ergo_layer_vertical_slice.py`). None have been loaded against full-scale physical `.safetensors` checkpoints on Trainium2 silicon yet.

| Archetype | Config File | Reference Architecture | Status |
| :--- | :--- | :--- | :--- |
| `sparse_moe` (GQA) | `ergo_1_1t_mxfp4.yaml` | `Amazon-FMR/Ergo` (1.1T MoE, MXFP4) | Gate 2 Priority Golden Path 1 (1-layer `.safetensors` sim slice tested) |
| `dense_gqa` | `llama3_dense_gqa.yaml` | Llama-3 / Qwen2.5 Dense GQA | Gate 2 Priority (Pool B / single-chip) |
| `hybrid_linear_ssm` | `qwen4_35b_a3b.yaml` | `Qwen/Qwen4-35B-A3B` (Gated DeltaNet + MoE + PLE) | Gate 2 Priority Golden Path 2 (FP8/BF16) |
| `sparse_moe` (MLA) | `deepseek_v3_mla.yaml` | DeepSeek-V3/R1 MLA + MoE | Scaffold |
| `sparse_moe` (MLA) | `deepseek_v41_flash_1214.yaml` | DeepSeek-V4.1-Flash-1214 (MoE + Engram DDR5) | Scaffold |
| `sparse_moe` (GQA) | `glm_moe.yaml` | GLM-MoE | Scaffold |
| `looped_recursive` | `glm_5_4_loop_moe.yaml` | GLM-5.4 Looped Transformer + MoE + MLA | Experimental Scaffold |
| `looped_recursive` | `looped_vme_vaegis.yaml` | VME / VAegis / Ouro recursive architectures | Experimental Scaffold |
| `dense_gqa` | `muse_glimmer_1_5_30b.yaml` | Muse-Glimmer-1.5-30B | Scaffold |
| `sparse_moe` (GQA) | `nemochonk_nano_95b_a7b.yaml` | NemoChonk-Nano-95B-A7B-Preview | Scaffold |
| `hybrid_linear_ssm` | `nemotron_cascade3_30b_a3b.yaml` | Nemotron-Labs-Cascade-3-30B-A3B (Mamba-2) | Experimental Scaffold |
| `sparse_moe` (GQA) | `hy41_flash_moe.yaml` | Hy4.1-flash | Scaffold |
| `sparse_moe` (GQA) | `ling_3_3_flash_moe.yaml` | Ling-3.3-flash | Scaffold |
| `hybrid_linear_ssm` | `qwen35_deltanet.yaml` | Qwen3.5 Gated DeltaNet | Experimental Scaffold |
| `multimodal_adapter` | `qwen_vl_audio.yaml` | Vision/Audio encoder + projector composition | Experimental Scaffold |

---

## 3. Next-Generation Silicon (`trn3`), Split-KV Cross-Core & `nki_comm` Phase 2

- **Cross-Core Split-KV Reduction:** `_flash_attn_gqa_split_kv_kernel` currently implements single-core tiled GQA causal FlashAttention; multi-core Split-KV partial LSE reduction (`num_kv_splits > 1`) is planned as a separate stage-2 reduction kernel.
- **`trn3` Hardware Profile (`configs/hardware/trn3_profile.yaml`, `src/nki_box/kernels/mxfp4/trn3_mx_matmul.py`):** Pre-hardware dispatch scaffold for native `nisa.nc_matmul_mx`; unverified on silicon.
- **Phase 2 `nki_comm` Inter-Stage P2P (`src/nki_box/kernels/comm/nki_comm_p2p.py`):** Static mailbox buckets (`1MB`/`8MB`/`32MB`) over `ncc.collective_permute` pass `nki.multi_rank_simulate` on CPU; physical `NeuronLink-v3` latency benchmarking vs Phase 1 POSIX SHM is Gate 2/3 scope.

---

## 4. Independent Milestone — Single-Node Spot QLoRA (`Amazon-FMR/Ergo` MXFP4)

*Separate from the current Inference/Serving scope. Requires physical `1× trn2.48xlarge` Spot (`192 vCPU`, `1,536 GiB` HBM3e) and new backward/training primitives not yet implemented in this repo.*

- **Frozen Base Model:** `Amazon-FMR/Ergo` MXFP4 (~`626 GB` packed weights) sharded across `16` chips / `64` LNCs (~`9.8 GiB/LNC` base weights, leaving ~`12.2 GiB/LNC` usable HBM3e headroom).
- **Trainable Adapters:** BF16 LoRA adapters (`q/k/v/o` + optional MoE router/expert projections) with FP32 AdamW optimizer states sharded via ZeRO-1 across the single node's `64` LNCs.
- **Prerequisites (Not Yet Implemented):**
  1. Backward pass autograd integration (`torch_neuronx` / NxD Training) or custom NKI backward kernels for LoRA + frozen MXFP4 base matmul (`dX = dY @ W_mxfp4^T` without storing FP32 weights).
  2. Training loop with activation checkpointing, gradient accumulation, and stochastic rounding (`NEURON_RT_STOCHASTIC_ROUNDING_EN=1`).
  3. Spot-resilient async **S3 adapter + optimizer checkpointing** over the `$0` `us-east-2` S3 VPC Gateway Endpoint (triggered on Young-Daly cadence and EC2 IMDSv2 2-minute Spot ITN).

---

## 5. Multi-Node Full Fine-Tuning Track (`Ergo-1.0-VN`, Gate 3+)

- **`src/nki_box/runtime/training_ergo_vn.py`:** Analytical HBM mesh estimator and Young-Daly checkpoint interval calculator for `2× trn2.48xlarge` (`32` chips / `128` LNCs / `3,072 GiB` HBM3e / `3.2 Tbps` EFAv3). Requires `384 vCPU` Spot quota (`L-6B0D517C`), live training loop implementation, and completion of Milestone 4 above.
