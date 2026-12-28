# SPDX-License-Identifier: Apache-2.0
"""Archetype 2: Sparse MoE transformer builder supporting both GQA and MLA attention."""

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


class SparseMoEArchetype(AbstractArchetype):
    """Canonical Sparse MoE builder (Amazon-FMR/Ergo, Qwen4-35B-A3B, DeepSeek-V3 MLA, GLM-MoE)."""

    archetype_kind = ArchetypeKind.SPARSE_MOE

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

        if model.num_routed_experts < 2:
            raise ValueError(
                f"SparseMoEArchetype requires num_routed_experts >= 2, got "
                f"{model.num_routed_experts} for model '{model.model_id}'"
            )

        attn_variant = (
            spec.structure.attention_variant if spec is not None else model.attention_variant
        )
        if attn_variant not in (
            AttentionVariant.GQA,
            AttentionVariant.SLIDING_GQA,
            AttentionVariant.MLA,
        ):
            raise ValueError(
                f"SparseMoEArchetype supports GQA, SLIDING_GQA, or MLA attention, "
                f"got '{attn_variant.value}'"
            )

        norm_kind = spec.structure.norm if spec is not None else "rmsnorm"
        activation = spec.structure.activation if spec is not None else "silu_glu"
        rope_kind = spec.structure.rope if spec is not None else "yarn"
        moe_routing = spec.structure.moe_routing if spec is not None else "topk_softmax"
        if moe_routing == "none":
            moe_routing = "topk_softmax"
        shared_mode = (
            spec.structure.shared_expert_mode
            if spec is not None
            else ("parallel_add" if model.num_shared_experts > 0 else "none")
        )
        is_mla = attn_variant == AttentionVariant.MLA

        h = model.hidden_size
        inter = model.intermediate_size
        topk = max(1, model.num_experts_per_tok)
        layer_type = "sparse_moe_mla" if is_mla else "sparse_moe_gqa"

        layers: list[LayerSpec] = []
        for idx in range(model.num_hidden_layers):
            attn_attrs: dict[str, object] = {
                "attention_variant": attn_variant.value,
                "num_attention_heads": model.num_attention_heads,
                "num_key_value_heads": model.num_key_value_heads,
                "head_dim": model.head_dim,
                "kv_cache_dtype": model.kv_cache_dtype,
                "rope": rope_kind,
                "mla_absorption": is_mla,
            }
            if is_mla:
                attn_attrs["kv_lora_rank"] = 512
                attn_attrs["qk_rope_head_dim"] = 64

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
                    quant_format=(
                        QuantFormat.BF16
                        if model.quant_format == QuantFormat.MXFP4
                        else model.quant_format
                    ),
                    attributes=attn_attrs,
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
                    op_name=f"layer_{idx}.sparse_moe_ffn",
                    primitive=PrimitiveName.MXFP4_GEMM_MOE,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=model.quant_format,
                    attributes={
                        "mode": "sparse_moe",
                        "num_routed_experts": model.num_routed_experts,
                        "num_shared_experts": model.num_shared_experts,
                        "num_experts_per_tok": topk,
                        "intermediate_size": inter,
                        "moe_routing": moe_routing,
                        "shared_expert_mode": shared_mode,
                        "activation": activation,
                    },
                ),
            ]
            layers.append(
                LayerSpec(
                    layer_index=idx,
                    layer_type=layer_type,
                    attention_variant=attn_variant,
                    ops=ops,
                )
            )

        return ArchetypeGraphIR(
            model_id=model.model_id,
            archetype=ArchetypeKind.SPARSE_MOE,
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
                f"Sparse MoE graph ({model.num_hidden_layers}L, {attn_variant.value.upper()}, "
                f"{model.num_routed_experts}+{model.num_shared_experts} experts, top-{topk}, "
                f"{model.quant_format.value})."
            ],
        )
