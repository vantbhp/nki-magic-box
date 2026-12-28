# SPDX-License-Identifier: Apache-2.0
"""Archetype 4: Looped / Recursive shared-weight depth transformer (VME, VAegis, Ouro)."""

from __future__ import annotations

from nki_box.archetypes.base import AbstractArchetype, ArchetypeGraphIR, LayerOpSpec, LayerSpec
from nki_box.contracts.archetype import (
    ArchetypeKind,
    ArchSpec,
    ModelMetadata,
    QuantFormat,
)
from nki_box.contracts.kernel import PrimitiveName


class LoopedRecursiveArchetype(AbstractArchetype):
    """Canonical shared-weight depth-looped transformer (VME / VAegis / Ouro)."""

    archetype_kind = ArchetypeKind.LOOPED_RECURSIVE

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

        spec_loops = spec.structure.num_recurrent_loops if spec is not None else 1
        num_loops = max(model.num_recurrent_loops, spec_loops)
        if num_loops < 1:
            raise ValueError(f"num_recurrent_loops must be >= 1, got {num_loops}")

        attn_variant = (
            spec.structure.attention_variant if spec is not None else model.attention_variant
        )
        norm_kind = spec.structure.norm if spec is not None else "rmsnorm"
        activation = spec.structure.activation if spec is not None else "silu_glu"
        h = model.hidden_size
        inter = model.intermediate_size

        layers: list[LayerSpec] = []
        for idx in range(model.num_hidden_layers):
            ops = [
                LayerOpSpec(
                    op_name=f"loop_block_{idx}.input_layernorm",
                    primitive=PrimitiveName.FUSED_RMSNORM_QUANT,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=QuantFormat.BF16,
                    attributes={
                        "norm": norm_kind,
                        "shared_weight_group": idx,
                        "num_recurrent_loops": num_loops,
                    },
                ),
                LayerOpSpec(
                    op_name=f"loop_block_{idx}.self_attn",
                    primitive=PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=model.quant_format,
                    attributes={
                        "attention_variant": attn_variant.value,
                        "num_attention_heads": model.num_attention_heads,
                        "num_key_value_heads": model.num_key_value_heads,
                        "head_dim": model.head_dim,
                        "kv_cache_dtype": model.kv_cache_dtype,
                        "shared_weight_group": idx,
                        "num_recurrent_loops": num_loops,
                    },
                ),
                LayerOpSpec(
                    op_name=f"loop_block_{idx}.post_attention_layernorm",
                    primitive=PrimitiveName.FUSED_RMSNORM_QUANT,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=QuantFormat.BF16,
                    attributes={"norm": norm_kind, "shared_weight_group": idx},
                ),
                LayerOpSpec(
                    op_name=f"loop_block_{idx}.recursive_ffn",
                    primitive=PrimitiveName.MXFP4_GEMM_MOE,
                    input_shape=(1, 128, h),
                    output_shape=(1, 128, h),
                    quant_format=model.quant_format,
                    attributes={
                        "mode": "looped_shared_ffn",
                        "intermediate_size": inter,
                        "activation": activation,
                        "shared_weight_group": idx,
                        "num_recurrent_loops": num_loops,
                        "adaptive_halt_gate": True,
                    },
                ),
            ]
            layers.append(
                LayerSpec(
                    layer_index=idx,
                    layer_type="looped_recursive_block",
                    attention_variant=attn_variant,
                    ops=ops,
                    recurrent_loop_count=num_loops,
                    is_shared_weight_loop=num_loops > 1,
                )
            )

        effective_depth = model.num_hidden_layers * num_loops
        return ArchetypeGraphIR(
            model_id=model.model_id,
            archetype=ArchetypeKind.LOOPED_RECURSIVE,
            attention_variant=attn_variant,
            quant_format=model.quant_format,
            num_hidden_layers=model.num_hidden_layers,
            effective_depth=effective_depth,
            num_recurrent_loops=num_loops,
            has_embed=True,
            has_lm_head=True,
            layers=layers,
            required_primitives=self.required_primitives(model, spec),
            notes=[
                f"Looped/Recursive graph: {model.num_hidden_layers} unique shared-weight layers "
                f"x {num_loops} depth loops = {effective_depth} effective depth (0 extra weight HBM)."
            ],
        )
