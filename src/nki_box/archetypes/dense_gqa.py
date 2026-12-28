# SPDX-License-Identifier: Apache-2.0
"""Archetype 1: Dense GQA / Sliding-GQA transformer builder (Llama, Qwen2/3, Mistral, Gemma)."""

from __future__ import annotations

from nki_box.archetypes.base import AbstractArchetype, ArchetypeGraphIR, LayerOpSpec, LayerSpec
from nki_box.contracts.archetype import (
    ArchetypeKind,
    ArchSpec,
    AttentionVariant,
    ModelMetadata,
    QuantFormat,
)
from nki_box.contracts.kernel import PrimitiveName


class DenseGQAArchetype(AbstractArchetype):
    """Canonical Dense Transformer with Grouped-Query Attention (GQA / Sliding-GQA) and GLU MLP."""

    archetype_kind = ArchetypeKind.DENSE_GQA

    def required_primitives(
        self,
        model: ModelMetadata,
        spec: ArchSpec | None = None,
    ) -> list[PrimitiveName]:
        del model, spec
        return [
            PrimitiveName.FUSED_RMSNORM_QUANT,
            PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
            PrimitiveName.MXFP4_GEMM_MOE,
            PrimitiveName.NKI_COMM_P2P,
        ]

    def build_graph(
        self,
        model: ModelMetadata,
        spec: ArchSpec | None = None,
        *,
        enable_ssm_experimental: bool = False,
    ) -> ArchetypeGraphIR:
        del enable_ssm_experimental
        self.validate_model(model)

        attn_variant = (
            spec.structure.attention_variant if spec is not None else model.attention_variant
        )
        if attn_variant not in (AttentionVariant.GQA, AttentionVariant.SLIDING_GQA):
            raise ValueError(
                f"DenseGQAArchetype supports GQA or SLIDING_GQA, got '{attn_variant.value}'"
            )

        norm_kind = spec.structure.norm if spec is not None else "rmsnorm"
        activation = spec.structure.activation if spec is not None else "silu_glu"
        rope_kind = spec.structure.rope if spec is not None else "standard"
        sliding_window = spec.structure.sliding_window if spec is not None else None
        h = model.hidden_size
        inter = model.intermediate_size
        kv_heads = model.num_key_value_heads
        q_heads = model.num_attention_heads

        layers: list[LayerSpec] = []
        for idx in range(model.num_hidden_layers):
            ops = [
                LayerOpSpec(
                    op_name=f"layer_{idx}.input_layernorm",
                    primitive=PrimitiveName.FUSED_RMSNORM_QUANT,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=QuantFormat.BF16,
                    attributes={"norm": norm_kind, "out_quant": model.quant_format.value},
                ),
                LayerOpSpec(
                    op_name=f"layer_{idx}.self_attn",
                    primitive=PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=model.quant_format,
                    attributes={
                        "attention_variant": attn_variant.value,
                        "num_attention_heads": q_heads,
                        "num_key_value_heads": kv_heads,
                        "head_dim": model.head_dim,
                        "kv_cache_dtype": model.kv_cache_dtype,
                        "rope": rope_kind,
                        "sliding_window": sliding_window,
                    },
                ),
                LayerOpSpec(
                    op_name=f"layer_{idx}.post_attention_layernorm",
                    primitive=PrimitiveName.FUSED_RMSNORM_QUANT,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=QuantFormat.BF16,
                    attributes={"norm": norm_kind, "out_quant": model.quant_format.value},
                ),
                LayerOpSpec(
                    op_name=f"layer_{idx}.dense_mlp",
                    primitive=PrimitiveName.MXFP4_GEMM_MOE,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=model.quant_format,
                    attributes={
                        "mode": "dense_glu",
                        "intermediate_size": inter,
                        "activation": activation,
                    },
                ),
            ]
            layers.append(
                LayerSpec(
                    layer_index=idx,
                    layer_type="dense_sliding_gqa"
                    if attn_variant == AttentionVariant.SLIDING_GQA
                    else "dense_gqa",
                    attention_variant=attn_variant,
                    ops=ops,
                )
            )

        return ArchetypeGraphIR(
            model_id=model.model_id,
            archetype=ArchetypeKind.DENSE_GQA,
            attention_variant=attn_variant,
            quant_format=model.quant_format,
            num_hidden_layers=model.num_hidden_layers,
            effective_depth=model.num_hidden_layers,
            num_recurrent_loops=1,
            has_embed=True,
            has_lm_head=True,
            layers=layers,
            required_primitives=self.required_primitives(model, spec),
            notes=[
                f"Dense GQA graph ({model.num_hidden_layers}L, {q_heads}Q/{kv_heads}KV, {model.quant_format.value})."
            ],
        )
