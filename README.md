# NKI Magic Box (`nki-magic-box`)

**Universal Adaptive Inference Engine & NKI Kernel Stack for AWS Trainium (`trn1` / `trn2` / `trn3`).**  
Clean-room `Apache-2.0` · Zero `vllm-neuron` dependency · Plug & Play `stack.yaml` + `nki-box` CLI · OpenAI & Anthropic API · Live 4×4 Torus Dashboard.

> **Release Stage:** `v0.1-gate1` (Pre-Silicon CPU Verification & Linux `x86_64` CI).  
> **Benchmark Transparency:** Physical `trn2.48xlarge` silicon throughput (`tok/s`), `TTFT`, `TPOT`, `neuron-explorer` `.ntff` profiles, and measured `$/1M tokens` are **not yet run** (`Chưa đo trên trn2 thật` — scheduled for Gate 2 upon AWS `us-east-2` Spot quota `L-6B0D517C` approval).

---

## Why NKI Magic Box?

Running any Hugging Face model on AWS Trainium2 (`trn2.48xlarge`: 16 chips, 64 LNC at `LNC=2`, `1,536 GiB` HBM3e, `4×4` 2D Torus `NeuronLink-v3`, `192` vCPU, `2 TB` DDR5) hits three walls: static graph shapes, missing kernels for new layers (`MXFP4`, `Gated DeltaNet`, `Mamba-2`, `Looped / Recursive`), and divergent tensor naming.

`nki-magic-box` solves all three with a clean-room **5 Archetypes × 5 NKI Primitives** architecture:

1. **Universal Archetype Graph Builder (5 Archetypes + 15 Ready-to-Launch ~20-Line YAML Mappers — Updated Dec 28, 2026):**
   - `dense_gqa` (`Llama`, `Qwen2/3`, `Mistral`, `Gemma`, `meta-models/Muse-Glimmer-1.5-30B`)
   - `sparse_moe` with pluggable `gqa | mla` attention (`Amazon-FMR/Ergo` 1.1T, **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** [552B MoE + 196B Engram DDR5 + 14B DSpark], **`mistralai/NemoChonk-Nano-95B-A7B-Preview`**, **`tencent/Hy4.1-flash`**, **`inclusionAI/Ling-3.3-flash`**, `DeepSeek-V3/R1`, `GLM-MoE`)
   - `hybrid_linear_ssm` (**`Qwen/Qwen4-35B-A3B`** [35B Gated DeltaNet/MoE + 20.5B PLE DDR5], **`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`**, `Qwen3.5 Gated DeltaNet` — isolated R&D track)
   - `looped_recursive` (**`zai-org/GLM-5.4`** [78L `26+2×28+24` Loop Transformer + 256 MoE + MLA/DSA], `VME`, `VAegis`, `Ouro`)
   - `multimodal_adapter` (`Vision / Audio` encoder + projector composing into any of the 4 backbones)
   - **First-Class `2 TB` Host DDR5 Offload Tier (`0 GiB` HBM3e):** Supports L2 Prefix/KV Cache offload AND sparse conditional embedding tables (**196B Engram** for `DeepSeek-V4.1-Flash-1214`, **20.5B PLE** for `Qwen4-35B-A3B`).
2. **5 Shared NKI Primitive Kernels (with Transparent TorchNeuron Auto-Fallback):**
   - `mxfp4_gemm` / `mxfp4_moe`: N-Pair nibble pre-packing + Dual-256 SBUF LUT (`nisa.nc_n_gather`) / NKI 0.8 `uint32` scalar ALU + DMA double-buffering (`4.625 MiB / 28 MiB` SBUF on `trn2`; hardware `nisa.nc_matmul_mx` dispatch on `trn3`)
   - `flash_attn_gqa_split_kv`: Global + Sliding Window + FP8 Split KV + MLA absorption (`nkilib` Apache-2.0 substrate) + **Host RAM KV Offload (`2 TB` DDR5)**
   - `linear_ssm_decode`: Chunkwise `C=128` prefill + SBUF-pinned recurrent decode (`nisa.dma_transpose`)
   - `fused_rmsnorm_quant`: In-SBUF RMSNorm + dynamic FP8/MXFP8 quantization
   - `nki_comm_p2p`: Phase 1 POSIX SHM (`M >= 5` micro-batches) → Phase 2 `1MB / 8MB / 32MB` Static Mailbox 1-hop P2P over `NeuronLink-v3`
3. **Adaptive Topology Planner (`4×4` 2D Torus, 100% Power-of-2 Collectives):**
   - `CANONICAL_10_4_2`: Pool A `Ergo 1.1T` MXFP4 (`PP=5 × TP=8` 1-hop Snake, `40` LNC) + Pool B Row 0 (`TP=16`, `70B–120B FP8`) + Pool C (`2` chips Shared Accel/Sandbox) — **100% contiguous `NEURON_RT_VISIBLE_CORES`**
   - `FLAGSHIP_TP64`: All 16 chips (`64` LNC) for single-model speed runs
   - `MULTI_MODEL_8_4_4`: Row-striped multi-flagship (`DeepSeek` + `GLM-MoE` + sidecar)
   - `HIGH_THROUGHPUT_16X1_DP`: **Up to 16 independent models** on a single `trn2.48xlarge` (`96 GiB` HBM3e per chip, e.g. `16 × Qwen4-35B-A3B`)
4. **Spot-Surviving 2-Layer Control Plane & Precision Dashboard:**
   - **Layer 3A (External Control Plane — Outside Spot):** Always-on OpenAI + Anthropic API Gateway, Fail-Closed PII Firewall, 3-Step Tiered Spot Failover (`0–90s Drain → 1.5–6m Bedrock/OpenRouter Overflow → Switchback`), and Graphite Ceramic Web Dashboard.
   - **Layer 3B (In-Node Host Hub — `192 vCPU + 2 TB DDR5`, `0 GiB` HBM3e):** Micro-batch pipeline scheduler (`M >= 5`, Chunked Prefill), CPU plugins (`Semantic Router`, `VAegis-Guard` ONNX, `Reranker`), S3 `.neff` / weight hydrator (`$0` VPC Gateway Endpoint), and IMDSv2 Spot Watcher.

---

## Quick Start (Gate 1 CPU — `$0` AWS Cost)

```bash
# 1. Install into a Python 3.11 virtualenv
uv sync --extra dev

# 2. Dry-run Adaptive Topology Planner on CPU ($0)
uv run nki-box plan configs/stacks/canonical_10_4_2.yaml --strict
uv run nki-box plan configs/stacks/multi_16x1_qwen4.yaml --strict

# 3. Run unit, simulator reference, gateway & governance checks
uv run pytest tests/unit tests/gateway tests/sim
uv run python scripts/ci/check_spdx.py
uv run python scripts/ci/check_clean_room.py
uv run python scripts/ci/anti_mockup_check.py

# 4. Build Web Dashboard SPA
npm --prefix dashboard ci && npm --prefix dashboard run typecheck && npm --prefix dashboard run build
```

## Long-Term Mission: `Ergo-1.0-VN`

Beyond universal Trainium2 serving, `nki-magic-box` builds the open-source training and serving substrate to fine-tune **`Amazon-FMR/Ergo` (1.1T MoE) → `Ergo-1.0-VN`** on `2× trn2.48xlarge` (`32` chips / `128` LNC / `3,072 GiB` HBM3e / `3.2 Tbps` EFAv3) — targeting Vietnam's largest open-weights fine-tuned reasoning & coding model.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
