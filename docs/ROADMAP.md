# Experimental Tracks & Roadmap

This document tracks scaffolds, extended model configs, and future hardware/training tracks that exist in the repository as pre-silicon designs or experimental code and are **not** claimed as production-verified in `v0.1.0-gate1`.

---

## 1. Extended Model Archetype YAML Mappers (Scaffold — Unverified Against Real Weights)

All 15 YAML mappers under `configs/archetypes/` are schema-tested against synthetic Hugging Face `config.json` fixtures (`tests/unit/test_archetype_mapper.py`). None have been loaded against physical `.safetensors` checkpoints on Trainium2 yet.

| Archetype | Config File | Reference Architecture | Status |
| :--- | :--- | :--- | :--- |
| `sparse_moe` (GQA) | `ergo_1_1t_mxfp4.yaml` | `Amazon-FMR/Ergo` (1.1T MoE, MXFP4) | Gate 2 Priority Golden Path 1 |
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

## 2. Host DDR5 Memory Tiering & Conditional Table Offload (`v0.3`)

- **L2 Prefix KV Cache Offloader (`src/nki_box/runtime/host_kv_offload.py`):** Chained SHA-256 `pa_block_size=32` LRU cache and `HostConditionalTableOffloader` (modeled for sparse conditional tables such as 196B Engram and 20.5B PLE) are unit-tested in host RAM; PCIe HBM3e ↔ DDR5 DMA hooks are scheduled after Gate 2 silicon bring-up.
- **MoE Hot/Cold Expert Tiering (`src/nki_box/runtime/expert_tiering.py`):** EWMA routing histogram + hysteresis swap planner unit-tested on CPU; async expert prefetch over PCIe is Gate 3 scope.

---

## 3. Next-Generation Silicon (`trn3`) & `nki_comm` Zero-PCIe Phase 2

- **`trn3` Hardware Profile (`configs/hardware/trn3_profile.yaml`, `src/nki_box/kernels/mxfp4/trn3_mx_matmul.py`):** Pre-hardware dispatch scaffold for native `nisa.nc_matmul_mx`; unverified on silicon.
- **Phase 2 `nki_comm` Inter-Stage P2P (`src/nki_box/kernels/comm/nki_comm_p2p.py`):** Static mailbox buckets (`1MB`/`8MB`/`32MB`) over `ncc.collective_permute` pass `nki.multi_rank_simulate` on CPU; physical `NeuronLink-v3` latency benchmarking vs Phase 1 POSIX SHM is Gate 2/3 scope.

---

## 4. Multi-Node Fine-Tuning Track (`Ergo-1.0-VN`, Gate 3)

- **`src/nki_box/runtime/training_ergo_vn.py`:** Analytical mesh planner and Young-Daly checkpoint interval calculator for `2× trn2.48xlarge` (`32` chips / `128` LNCs / `3,072 GiB` HBM3e / `3.2 Tbps` EFAv3) targeting open-weights Vietnamese fine-tuning of `Amazon-FMR/Ergo` (`Ergo-1.0-VN`). Requires `384 vCPU` Spot quota (`L-6B0D517C`) and Gate 2 single-node validation first.
