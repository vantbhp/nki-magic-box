# SPDX-License-Identifier: Apache-2.0
"""Archetype 3: Hybrid Linear Attention / SSM builder (Qwen3.5 Gated DeltaNet, Mamba-2)."""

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


class HybridLinearSSMArchetype(AbstractArchetype):
    """Canonical Hybrid Linear-Attention / SSM builder with isolated experimental track gating."""

    archetype_kind = ArchetypeKind.HYBRID_LINEAR_SSM

    def required_primitives(
        self,
        model: ModelMetadata,
        spec: ArchSpec | None = None,
    ) -> list[PrimitiveName]:
        del model, spec
        return [
            PrimitiveName.FUSED_RMSNORM_QUANT,
            PrimitiveName.LINEAR_SSM_DECODE,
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
        self.validate_model(model)

        ssm_variant = (
            spec.structure.attention_variant if spec is not None else model.attention_variant
        )
        if ssm_variant not in (AttentionVariant.LINEAR_DELTANET, AttentionVariant.MAMBA2):
            ssm_variant = AttentionVariant.LINEAR_DELTANET

        norm_kind = spec.structure.norm if spec is not None else "rmsnorm"
        activation = spec.structure.activation if spec is not None else "silu_glu"
        h = model.hidden_size
        inter = model.intermediate_size

        layers: list[LayerSpec] = []
        ssm_layer_count = 0
        anchor_gqa_count = 0

        for idx in range(model.num_hidden_layers):
            # Hybrid 3:1 schedule: every 4th layer (or last layer if <4L) is a full GQA anchor
            is_gqa_anchor = (idx % 4 == 3) or (
                model.num_hidden_layers < 4 and idx == model.num_hidden_layers - 1
            )
            if is_gqa_anchor:
                anchor_gqa_count += 1
                mixer_op = LayerOpSpec(
                    op_name=f"layer_{idx}.anchor_gqa_attn",
                    primitive=PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=model.quant_format,
                    attributes={
                        "attention_variant": AttentionVariant.GQA.value,
                        "num_attention_heads": model.num_attention_heads,
                        "num_key_value_heads": model.num_key_value_heads,
                        "head_dim": model.head_dim,
                        "kv_cache_dtype": model.kv_cache_dtype,
                    },
                )
                layer_variant = AttentionVariant.GQA
                layer_type = "hybrid_anchor_gqa"
                experimental = False
            else:
                ssm_layer_count += 1
                mixer_op = LayerOpSpec(
                    op_name=f"layer_{idx}.linear_ssm_mixer",
                    primitive=PrimitiveName.LINEAR_SSM_DECODE,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=model.quant_format,
                    attributes={
                        "ssm_variant": ssm_variant.value,
                        "chunk_size": 128,
                        "sbuf_pinned_state": True,
                        "experimental_enabled": enable_ssm_experimental,
                    },
                )
                layer_variant = ssm_variant
                layer_type = f"hybrid_{ssm_variant.value}"
                experimental = True

            ops = [
                LayerOpSpec(
                    op_name=f"layer_{idx}.input_layernorm",
                    primitive=PrimitiveName.FUSED_RMSNORM_QUANT,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=QuantFormat.BF16,
                    attributes={"norm": norm_kind, "out_quant": model.quant_format.value},
                ),
                mixer_op,
                LayerOpSpec(
                    op_name=f"layer_{idx}.post_mixer_layernorm",
                    primitive=PrimitiveName.FUSED_RMSNORM_QUANT,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=QuantFormat.BF16,
                    attributes={"norm": norm_kind, "out_quant": model.quant_format.value},
                ),
                LayerOpSpec(
                    op_name=f"layer_{idx}.ffn",
                    primitive=PrimitiveName.MXFP4_GEMM_MOE,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=model.quant_format,
                    attributes={
                        "mode": "sparse_moe" if model.num_routed_experts > 0 else "dense_glu",
                        "intermediate_size": inter,
                        "num_routed_experts": model.num_routed_experts,
                        "activation": activation,
                    },
                ),
            ]
            layers.append(
                LayerSpec(
                    layer_index=idx,
                    layer_type=layer_type,
                    attention_variant=layer_variant,
                    ops=ops,
                    experimental=experimental,
                )
            )

        track_status = (
            "ENABLED (NKI linear_ssm_decode active on trn2/trn3)"
            if enable_ssm_experimental
            else "DISABLED (SSM layers routed to TorchNeuron fallback)"
        )
        return ArchetypeGraphIR(
            model_id=model.model_id,
            archetype=ArchetypeKind.HYBRID_LINEAR_SSM,
            attention_variant=ssm_variant,
            quant_format=model.quant_format,
            num_hidden_layers=model.num_hidden_layers,
            effective_depth=model.num_hidden_layers,
            num_recurrent_loops=1,
            has_embed=True,
            has_lm_head=True,
            layers=layers,
            required_primitives=self.required_primitives(model, spec),
            notes=[
                f"Hybrid Linear/SSM graph ({ssm_layer_count} {ssm_variant.value} + "
                f"{anchor_gqa_count} GQA anchor layers); experimental track: {track_status}."
            ],
        )
