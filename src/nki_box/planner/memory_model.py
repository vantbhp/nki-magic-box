# SPDX-License-Identifier: Apache-2.0
"""HBM3e weight footprint, KV cache byte math, and NxDI PagedAttention block capacity estimator."""

from __future__ import annotations

import math
from dataclasses import dataclass

from nki_box.contracts.archetype import (
    ArchetypeKind,
    AttentionVariant,
    ModelMetadata,
    QuantFormat,
)

GIB_BYTES: int = 1024**3
DEFAULT_PA_BLOCK_SIZE: int = 32
MLA_KV_LATENT_DIM: int = 576  # DeepSeek-V3 kv_lora_rank (512) + qk_rope_head_dim (64)
MXFP4_ALIGNMENT_OVERHEAD: float = 1.015  # 128-partition N-Pair HBM tile alignment overhead


@dataclass(frozen=True)
class ModelMemoryBreakdown:
    """Component-level HBM3e weight breakdown in GiB."""

    embed_gib: float
    lm_head_gib: float
    per_layer_sharded_gib: float
    per_layer_replicated_gib: float
    final_norm_gib: float
    total_gib: float


def bytes_per_param(quant_format: QuantFormat) -> float:
    """Return exact average bytes per parameter for a given weight QuantFormat."""
    if quant_format in (QuantFormat.BF16, QuantFormat.FP16):
        return 2.0
    if quant_format == QuantFormat.FP8_E4M3:
        return 1.0
    if quant_format == QuantFormat.MXFP8:
        # 1B FP8 payload + 1B E8M0 shared scale per 32-element block
        return 1.0 + (1.0 / 32.0)
    if quant_format == QuantFormat.MXFP4:
        # 0.5B FP4 payload + 1B E8M0 shared scale per 32-element block
        return 0.5 + (1.0 / 32.0)
    raise ValueError(f"Unsupported QuantFormat: {quant_format}")


def _attention_params_per_layer(model: ModelMetadata) -> int:
    q_dim = model.num_attention_heads * model.head_dim
    kv_dim = model.num_key_value_heads * model.head_dim
    if model.attention_variant == AttentionVariant.MLA:
        # DeepSeek-style compressed KV/Q LoRA projections + output projection
        q_lora = min(1536, model.hidden_size // 4)
        kv_lora = 512
        q_proj = model.hidden_size * q_lora + q_lora * q_dim
        kv_proj = model.hidden_size * (kv_lora + 64) + kv_lora * (2 * q_dim)
        o_proj = q_dim * model.hidden_size
        return q_proj + kv_proj + o_proj
    return model.hidden_size * (q_dim + 2 * kv_dim) + q_dim * model.hidden_size


def estimate_model_memory_breakdown(model: ModelMetadata) -> ModelMemoryBreakdown:
    """Compute exact component-wise HBM weight footprint in GiB for a ModelMetadata."""
    bf16_bpp = 2.0
    quant_bpp = bytes_per_param(model.quant_format)

    embed_params = model.vocab_size * model.hidden_size
    lm_head_params = 0 if model.tie_word_embeddings else model.vocab_size * model.hidden_size
    final_norm_params = model.hidden_size

    embed_bytes = float(embed_params) * bf16_bpp
    lm_head_bytes = float(lm_head_params) * bf16_bpp
    final_norm_bytes = float(final_norm_params) * bf16_bpp

    # Per-layer components
    attn_params = _attention_params_per_layer(model)
    norm_params = 2 * model.hidden_size
    router_params = model.hidden_size * model.num_routed_experts

    if model.num_routed_experts > 0:
        routed_mlp_params = model.num_routed_experts * 3 * model.hidden_size * model.intermediate_size
        shared_mlp_params = model.num_shared_experts * 3 * model.hidden_size * model.intermediate_size
        dense_mlp_params = 0
    else:
        routed_mlp_params = 0
        shared_mlp_params = 0
        dense_mlp_params = 3 * model.hidden_size * model.intermediate_size

    # Unquantized exclusion policy:
    # - embed, lm_head, norms, router always stay BF16.
    # - Under MXFP4, attention + shared experts remain BF16 while routed MoE / dense MLP use MXFP4.
    # - Under FP8/MXFP8/BF16/FP16, attention + all MLP/MoE projections use `quant_bpp`.
    if model.quant_format == QuantFormat.MXFP4:
        attn_bytes = float(attn_params) * bf16_bpp
        shared_bytes = float(shared_mlp_params) * bf16_bpp
        quant_mlp_bytes = (
            float(routed_mlp_params + dense_mlp_params) * quant_bpp * MXFP4_ALIGNMENT_OVERHEAD
        )
    else:
        attn_bytes = float(attn_params) * quant_bpp
        shared_bytes = float(shared_mlp_params) * quant_bpp
        quant_mlp_bytes = float(routed_mlp_params + dense_mlp_params) * quant_bpp

    router_bytes = float(router_params) * bf16_bpp
    norm_bytes = float(norm_params) * bf16_bpp

    per_layer_sharded_bytes = attn_bytes + shared_bytes + quant_mlp_bytes + router_bytes
    per_layer_replicated_bytes = norm_bytes

    total_bytes = (
        embed_bytes
        + lm_head_bytes
        + final_norm_bytes
        + float(model.num_hidden_layers) * (per_layer_sharded_bytes + per_layer_replicated_bytes)
    )

    if model.weights_gib_override is not None and total_bytes > 0.0:
        scale = (model.weights_gib_override * GIB_BYTES) / total_bytes
        embed_bytes *= scale
        lm_head_bytes *= scale
        final_norm_bytes *= scale
        per_layer_sharded_bytes *= scale
        per_layer_replicated_bytes *= scale
        total_bytes = model.weights_gib_override * GIB_BYTES

    return ModelMemoryBreakdown(
        embed_gib=embed_bytes / GIB_BYTES,
        lm_head_gib=lm_head_bytes / GIB_BYTES,
        per_layer_sharded_gib=per_layer_sharded_bytes / GIB_BYTES,
        per_layer_replicated_gib=per_layer_replicated_bytes / GIB_BYTES,
        final_norm_gib=final_norm_bytes / GIB_BYTES,
        total_gib=total_bytes / GIB_BYTES,
    )


def estimate_model_hbm_gib(model: ModelMetadata) -> float:
    """Estimate total model weight footprint in GiB of HBM3e."""
    return round(estimate_model_memory_breakdown(model).total_gib, 4)


def estimate_stage_weights_gib_per_lnc(
    model: ModelMetadata,
    tp_degree: int,
    stage_layers: int,
    *,
    has_embed: bool,
    has_lm_head: bool,
) -> float:
    """Compute per-LNC weight footprint in GiB for one pipeline stage sharded across `tp_degree`."""
    if tp_degree < 1:
        raise ValueError(f"tp_degree must be >= 1, got {tp_degree}")
    if stage_layers < 0:
        raise ValueError(f"stage_layers must be >= 0, got {stage_layers}")

    bd = estimate_model_memory_breakdown(model)
    weights_gib = (
        stage_layers * (bd.per_layer_sharded_gib / tp_degree + bd.per_layer_replicated_gib)
    )
    if has_embed:
        weights_gib += bd.embed_gib / tp_degree
    if has_lm_head:
        weights_gib += bd.lm_head_gib / tp_degree + bd.final_norm_gib
    return round(weights_gib, 4)


def estimate_pa_block_bytes_per_lnc(
    model: ModelMetadata,
    tp_degree: int,
    stage_layers: int,
    pa_block_size: int = DEFAULT_PA_BLOCK_SIZE,
) -> int:
    """Compute exact bytes per LNC for one NxDI PagedAttention KV block (`pa_block_size` tokens).

    Recognizes `fp8_e4m3` (1 B/elem + per-head-block FP32 scale) vs `bf16` (2 B/elem) and
    adds 64-byte aligned per-layer block table/descriptor metadata overhead.
    """
    if tp_degree < 1:
        raise ValueError(f"tp_degree must be >= 1, got {tp_degree}")
    if stage_layers < 1:
        raise ValueError(f"stage_layers must be >= 1, got {stage_layers}")
    if pa_block_size < 1:
        raise ValueError(f"pa_block_size must be >= 1, got {pa_block_size}")

    elem_bytes = 1 if model.kv_cache_dtype == "fp8_e4m3" else 2

    if model.attention_variant == AttentionVariant.MLA:
        # MLA caches the compressed KV latent per layer (replicated across TP ranks)
        raw_bytes_per_token_per_layer = MLA_KV_LATENT_DIM * elem_bytes
        scale_bytes_per_layer_per_block = 4 if model.kv_cache_dtype == "fp8_e4m3" else 0
    else:
        # GQA / Sliding GQA / Hybrid: when tp_degree > num_kv_heads, NxDI replicates KV heads
        kv_heads_per_lnc = max(1, math.ceil(model.num_key_value_heads / tp_degree))
        raw_bytes_per_token_per_layer = 2 * kv_heads_per_lnc * model.head_dim * elem_bytes
        scale_bytes_per_layer_per_block = (
            2 * kv_heads_per_lnc * 4 if model.kv_cache_dtype == "fp8_e4m3" else 0
        )

    payload_bytes = raw_bytes_per_token_per_layer * pa_block_size * stage_layers
    scale_bytes = scale_bytes_per_layer_per_block * stage_layers
    block_table_metadata_bytes = 64 * stage_layers
    return payload_bytes + scale_bytes + block_table_metadata_bytes


def estimate_kv_bytes_per_token_per_lnc(
    model: ModelMetadata,
    tp_degree: int,
    stage_layers: int,
    pa_block_size: int = DEFAULT_PA_BLOCK_SIZE,
) -> float:
    """Return effective KV cache bytes per token per LNC including `pa_block_size` NxDI overhead."""
    block_bytes = estimate_pa_block_bytes_per_lnc(
        model=model,
        tp_degree=tp_degree,
        stage_layers=stage_layers,
        pa_block_size=pa_block_size,
    )
    return block_bytes / float(pa_block_size)


def estimate_pa_num_blocks(
    kv_headroom_gib_per_lnc: float,
    model: ModelMetadata,
    tp_degree: int,
    stage_layers: int,
    pa_block_size: int = DEFAULT_PA_BLOCK_SIZE,
) -> int:
    """Compute maximum NxDI `pa_num_blocks` capacity fitting in `kv_headroom_gib_per_lnc`."""
    if kv_headroom_gib_per_lnc <= 0.0:
        return 0
    block_bytes = estimate_pa_block_bytes_per_lnc(
        model=model,
        tp_degree=tp_degree,
        stage_layers=stage_layers,
        pa_block_size=pa_block_size,
    )
    headroom_bytes = int(kv_headroom_gib_per_lnc * GIB_BYTES)
    return headroom_bytes // block_bytes


def estimate_max_kv_tokens(
    kv_headroom_gib_per_lnc: float,
    model: ModelMetadata,
    tp_degree: int,
    stage_layers: int,
    pa_block_size: int = DEFAULT_PA_BLOCK_SIZE,
) -> int:
    """Compute total KV token capacity per LNC from remaining HBM headroom."""
    return (
        estimate_pa_num_blocks(
            kv_headroom_gib_per_lnc=kv_headroom_gib_per_lnc,
            model=model,
            tp_degree=tp_degree,
            stage_layers=stage_layers,
            pa_block_size=pa_block_size,
        )
        * pa_block_size
    )


# Realistic default dimensions for known flagship and workhorse models.
KNOWN_MODELS: dict[str, ModelMetadata] = {
    "Amazon-FMR/Ergo": ModelMetadata(
        model_id="Amazon-FMR/Ergo",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.MXFP4,
        num_hidden_layers=64,
        hidden_size=8192,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=262144,
        intermediate_size=2712,
        num_routed_experts=256,
        num_shared_experts=1,
        num_experts_per_tok=8,
        max_position_embeddings=1048576,
        tie_word_embeddings=False,
        kv_cache_dtype="fp8_e4m3",
    ),
    "Qwen4-35B-A3B": ModelMetadata(
        model_id="Qwen4-35B-A3B",
        archetype=ArchetypeKind.HYBRID_LINEAR_SSM,
        attention_variant=AttentionVariant.LINEAR_DELTANET,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=40,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        vocab_size=248320,
        intermediate_size=512,
        num_routed_experts=256,
        num_shared_experts=1,
        num_experts_per_tok=8,
        max_position_embeddings=1048576,
        tie_word_embeddings=False,
        kv_cache_dtype="fp8_e4m3",
    ),
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": ModelMetadata(
        model_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.MLA,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=40,
        hidden_size=5120,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        vocab_size=129280,
        intermediate_size=2048,
        num_routed_experts=384,
        num_shared_experts=1,
        num_experts_per_tok=6,
        max_position_embeddings=1048576,
        tie_word_embeddings=False,
        weights_gib_override=514.1,
        kv_cache_dtype="fp8_e4m3",
    ),
    "zai-org/GLM-5.4": ModelMetadata(
        model_id="zai-org/GLM-5.4",
        archetype=ArchetypeKind.LOOPED_RECURSIVE,
        attention_variant=AttentionVariant.MLA,
        quant_format=QuantFormat.MXFP4,
        num_hidden_layers=78,
        hidden_size=6144,
        num_attention_heads=64,
        num_key_value_heads=64,
        head_dim=128,
        vocab_size=154880,
        intermediate_size=1536,
        num_routed_experts=256,
        num_shared_experts=1,
        num_experts_per_tok=8,
        num_recurrent_loops=2,
        max_position_embeddings=1048576,
        tie_word_embeddings=False,
        weights_gib_override=371.1,
        kv_cache_dtype="fp8_e4m3",
    ),
    "meta-models/Muse-Glimmer-1.5-30B": ModelMetadata(
        model_id="meta-models/Muse-Glimmer-1.5-30B",
        archetype=ArchetypeKind.DENSE_GQA,
        attention_variant=AttentionVariant.SLIDING_GQA,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=52,
        hidden_size=6656,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=202048,
        intermediate_size=18432,
        max_position_embeddings=1048576,
        tie_word_embeddings=False,
        weights_gib_override=28.5,
        kv_cache_dtype="fp8_e4m3",
    ),
    "mistralai/NemoChonk-Nano-95B-A7B-Preview": ModelMetadata(
        model_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=72,
        hidden_size=3072,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=256,
        vocab_size=262144,
        intermediate_size=12288,
        num_routed_experts=128,
        num_shared_experts=1,
        num_experts_per_tok=6,
        max_position_embeddings=1048576,
        tie_word_embeddings=False,
        weights_gib_override=88.5,
        kv_cache_dtype="fp8_e4m3",
    ),
    "nvidia/Nemotron-Labs-Cascade-3-30B-A3B": ModelMetadata(
        model_id="nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
        archetype=ArchetypeKind.HYBRID_LINEAR_SSM,
        attention_variant=AttentionVariant.MAMBA2,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=52,
        hidden_size=2688,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=131072,
        intermediate_size=1856,
        num_routed_experts=128,
        num_shared_experts=1,
        num_experts_per_tok=6,
        max_position_embeddings=1048576,
        tie_word_embeddings=False,
        weights_gib_override=28.5,
        kv_cache_dtype="fp8_e4m3",
    ),
    "tencent/Hy4.1-flash": ModelMetadata(
        model_id="tencent/Hy4.1-flash",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.MLA,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=42,
        hidden_size=3072,
        num_attention_heads=32,
        num_key_value_heads=32,
        head_dim=64,
        vocab_size=120832,
        intermediate_size=1024,
        num_routed_experts=512,
        num_shared_experts=1,
        num_experts_per_tok=16,
        max_position_embeddings=1048576,
        tie_word_embeddings=False,
        weights_gib_override=120.0,
        kv_cache_dtype="fp8_e4m3",
    ),
    "inclusionAI/Ling-3.3-flash": ModelMetadata(
        model_id="inclusionAI/Ling-3.3-flash",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.MLA,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=72,
        hidden_size=4096,
        num_attention_heads=64,
        num_key_value_heads=64,
        head_dim=128,
        vocab_size=157184,
        intermediate_size=1024,
        num_routed_experts=512,
        num_shared_experts=1,
        num_experts_per_tok=8,
        max_position_embeddings=1048576,
        tie_word_embeddings=False,
        weights_gib_override=190.0,
        kv_cache_dtype="fp8_e4m3",
    ),
    "DeepSeek-V3": ModelMetadata(
        model_id="DeepSeek-V3",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.MLA,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=61,
        hidden_size=7168,
        num_attention_heads=128,
        num_key_value_heads=128,
        head_dim=128,
        vocab_size=129280,
        intermediate_size=1952,
        num_routed_experts=256,
        num_shared_experts=1,
        num_experts_per_tok=8,
        max_position_embeddings=131072,
        tie_word_embeddings=False,
        kv_cache_dtype="fp8_e4m3",
    ),
    "GLM-MoE": ModelMetadata(
        model_id="GLM-MoE",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=92,
        hidden_size=5120,
        num_attention_heads=96,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151552,
        intermediate_size=1488,
        num_routed_experts=160,
        num_shared_experts=1,
        num_experts_per_tok=8,
        max_position_embeddings=131072,
        tie_word_embeddings=False,
        kv_cache_dtype="fp8_e4m3",
    ),
    "Workhorse-70B-FP8": ModelMetadata(
        model_id="Workhorse-70B-FP8",
        archetype=ArchetypeKind.DENSE_GQA,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=80,
        hidden_size=8192,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=128256,
        intermediate_size=28672,
        num_routed_experts=0,
        num_shared_experts=0,
        num_experts_per_tok=0,
        max_position_embeddings=131072,
        tie_word_embeddings=False,
        kv_cache_dtype="fp8_e4m3",
    ),
    "BGE-M3": ModelMetadata(
        model_id="BGE-M3",
        archetype=ArchetypeKind.DENSE_GQA,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.BF16,
        num_hidden_layers=24,
        hidden_size=1024,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=64,
        vocab_size=250002,
        intermediate_size=4096,
        num_routed_experts=0,
        num_shared_experts=0,
        num_experts_per_tok=0,
        max_position_embeddings=8192,
        tie_word_embeddings=True,
        weights_gib_override=2.2,
        kv_cache_dtype="bf16",
    ),
    "Llama-3.2-3B": ModelMetadata(
        model_id="Llama-3.2-3B",
        archetype=ArchetypeKind.DENSE_GQA,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.BF16,
        num_hidden_layers=28,
        hidden_size=3072,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=128256,
        intermediate_size=8192,
        num_routed_experts=0,
        num_shared_experts=0,
        num_experts_per_tok=0,
        max_position_embeddings=131072,
        tie_word_embeddings=True,
        kv_cache_dtype="bf16",
    ),
}

_MODEL_ALIASES: dict[str, str] = {
    "ergo": "Amazon-FMR/Ergo",
    "amazon-fmr/ergo": "Amazon-FMR/Ergo",
    "ergo-1.1t": "Amazon-FMR/Ergo",
    "ergo-1.0-vn": "Amazon-FMR/Ergo",
    "qwen4-35b-a3b": "Qwen4-35B-A3B",
    "qwen/qwen4-35b-a3b": "Qwen4-35B-A3B",
    "qwen4": "Qwen4-35B-A3B",
    "deepseek-v4.1": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-v4.1-flash": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-v4.1-flash-1214": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/deepseek-v4.1-flash-1214": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "glm-5.4": "zai-org/GLM-5.4",
    "zai-org/glm-5.4": "zai-org/GLM-5.4",
    "muse-glimmer": "meta-models/Muse-Glimmer-1.5-30B",
    "muse-glimmer-1.5-30b": "meta-models/Muse-Glimmer-1.5-30B",
    "nemochonk": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "nemotron-cascade-3": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
    "hy4.1-flash": "tencent/Hy4.1-flash",
    "ling-3.3-flash": "inclusionAI/Ling-3.3-flash",
    "deepseek-v3": "DeepSeek-V3",
    "deepseek-r1": "DeepSeek-V3",
    "deepseek-ai/deepseek-v3": "DeepSeek-V3",
    "glm-moe": "GLM-MoE",
    "glm-4.5": "GLM-MoE",
    "workhorse-70b-fp8": "Workhorse-70B-FP8",
    "workhorse-70b": "Workhorse-70B-FP8",
    "llama-3.3-70b": "Workhorse-70B-FP8",
    "bge-m3": "BGE-M3",
    "baai/bge-m3": "BGE-M3",
    "llama-3.2-3b": "Llama-3.2-3B",
}


def get_default_model_metadata(
    model_id: str,
    quant_format: QuantFormat | None = None,
) -> ModelMetadata:
    """Return a copy of known flagship ModelMetadata (matching aliases case-insensitively)."""
    if model_id in KNOWN_MODELS:
        base = KNOWN_MODELS[model_id]
    else:
        normalized = model_id.strip().lower()
        canonical = _MODEL_ALIASES.get(normalized)
        if canonical is None:
            for alias, target in _MODEL_ALIASES.items():
                if alias in normalized:
                    canonical = target
                    break
        if canonical is not None:
            base = KNOWN_MODELS[canonical].model_copy(update={"model_id": model_id})
        else:
            # Conservative 8B dense fallback for unknown model IDs
            base = ModelMetadata(
                model_id=model_id,
                archetype=ArchetypeKind.DENSE_GQA,
                attention_variant=AttentionVariant.GQA,
                quant_format=quant_format or QuantFormat.FP8_E4M3,
                num_hidden_layers=32,
                hidden_size=4096,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
                vocab_size=128256,
                intermediate_size=14336,
                kv_cache_dtype="fp8_e4m3",
            )

    if quant_format is not None and quant_format != base.quant_format:
        updates: dict[str, object] = {"quant_format": quant_format}
        if base.weights_gib_override is not None:
            # Rescale explicit override proportionally when quant_format changes
            ratio = bytes_per_param(quant_format) / bytes_per_param(base.quant_format)
            updates["weights_gib_override"] = round(base.weights_gib_override * ratio, 4)
        return base.model_copy(update=updates)

    return base.model_copy(deep=True)
