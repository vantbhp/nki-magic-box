# SPDX-License-Identifier: Apache-2.0
"""Archetype 5: Multimodal Adapter (Vision ViT/SigLIP + Audio Encoder + Projector) wrapper."""

from __future__ import annotations

from typing import Literal

from nki_box.archetypes.base import AbstractArchetype, ArchetypeGraphIR, LayerOpSpec, LayerSpec
from nki_box.archetypes.dense_gqa import DenseGQAArchetype
from nki_box.archetypes.hybrid_linear_ssm import HybridLinearSSMArchetype
from nki_box.archetypes.looped_recursive import LoopedRecursiveArchetype
from nki_box.archetypes.sparse_moe import SparseMoEArchetype
from nki_box.contracts.archetype import (
    ArchetypeKind,
    ArchSpec,
    AttentionVariant,
    ModelMetadata,
    QuantFormat,
)
from nki_box.contracts.kernel import PrimitiveName

ModalityKind = Literal["vision", "audio"]

_BACKBONE_BUILDERS: dict[ArchetypeKind, AbstractArchetype] = {
    ArchetypeKind.DENSE_GQA: DenseGQAArchetype(),
    ArchetypeKind.SPARSE_MOE: SparseMoEArchetype(),
    ArchetypeKind.HYBRID_LINEAR_SSM: HybridLinearSSMArchetype(),
    ArchetypeKind.LOOPED_RECURSIVE: LoopedRecursiveArchetype(),
}


def _resolve_backbone_kind(model: ModelMetadata, spec: ArchSpec | None) -> ArchetypeKind:
    if spec is not None and spec.structure.backbone_archetype is not None:
        backbone = spec.structure.backbone_archetype
        if backbone == ArchetypeKind.MULTIMODAL_ADAPTER:
            raise ValueError("MultimodalAdapterArchetype backbone_archetype cannot be self-nested")
        return backbone
    if model.num_recurrent_loops > 1:
        return ArchetypeKind.LOOPED_RECURSIVE
    if model.attention_variant in (AttentionVariant.LINEAR_DELTANET, AttentionVariant.MAMBA2):
        return ArchetypeKind.HYBRID_LINEAR_SSM
    if model.num_routed_experts >= 2:
        return ArchetypeKind.SPARSE_MOE
    return ArchetypeKind.DENSE_GQA


def _resolve_modalities(spec: ArchSpec | None) -> list[ModalityKind]:
    if spec is not None and spec.structure.multimodal_modalities:
        return list(spec.structure.multimodal_modalities)
    return ["vision", "audio"]


class MultimodalAdapterArchetype(AbstractArchetype):
    """Compositional Vision (ViT/SigLIP) + Audio Encoder + Projector wrapping any of the 4 backbones."""

    archetype_kind = ArchetypeKind.MULTIMODAL_ADAPTER

    def required_primitives(
        self,
        model: ModelMetadata,
        spec: ArchSpec | None = None,
    ) -> list[PrimitiveName]:
        backbone_kind = _resolve_backbone_kind(model, spec)
        backbone_builder = _BACKBONE_BUILDERS[backbone_kind]
        backbone_model = model.model_copy(update={"archetype": backbone_kind})
        backbone_spec = (
            spec.model_copy(update={"archetype": backbone_kind}) if spec is not None else None
        )
        return backbone_builder.required_primitives(backbone_model, backbone_spec)

    def build_graph(
        self,
        model: ModelMetadata,
        spec: ArchSpec | None = None,
        *,
        enable_ssm_experimental: bool = False,
    ) -> ArchetypeGraphIR:
        self.validate_model(model)
        backbone_kind = _resolve_backbone_kind(model, spec)
        modalities = _resolve_modalities(spec)

        backbone_builder = _BACKBONE_BUILDERS[backbone_kind]
        backbone_model = model.model_copy(update={"archetype": backbone_kind})
        backbone_spec = (
            spec.model_copy(update={"archetype": backbone_kind}) if spec is not None else None
        )
        backbone_ir = backbone_builder.build_graph(
            backbone_model,
            backbone_spec,
            enable_ssm_experimental=enable_ssm_experimental,
        )

        h = model.hidden_size
        adapter_layers: list[LayerSpec] = []
        next_idx = 0

        if "vision" in modalities:
            vision_dim = 1152  # SigLIP / ViT-SO400M canonical hidden dim
            adapter_layers.append(
                LayerSpec(
                    layer_index=next_idx,
                    layer_type="vision_encoder_projector",
                    attention_variant=AttentionVariant.GQA,
                    ops=[
                        LayerOpSpec(
                            op_name="vision.vit_siglip_encoder",
                            primitive=PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
                            input_shape=(1, 256, vision_dim),
                            output_shape=(1, 256, vision_dim),
                            quant_format=QuantFormat.BF16,
                            attributes={"encoder_family": "vit_siglip", "patch_size": 14},
                        ),
                        LayerOpSpec(
                            op_name="vision.mm_projector",
                            primitive=PrimitiveName.MXFP4_GEMM_MOE,
                            input_shape=(1, 256, vision_dim),
                            output_shape=(1, 256, h),
                            quant_format=QuantFormat.BF16,
                            attributes={"mode": "mlp_projector", "modality": "vision"},
                        ),
                    ],
                )
            )
            next_idx += 1

        if "audio" in modalities:
            audio_dim = 1280  # Whisper-large / Qwen-Audio canonical hidden dim
            adapter_layers.append(
                LayerSpec(
                    layer_index=next_idx,
                    layer_type="audio_encoder_projector",
                    attention_variant=AttentionVariant.GQA,
                    ops=[
                        LayerOpSpec(
                            op_name="audio.encoder",
                            primitive=PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
                            input_shape=(1, 150, audio_dim),
                            output_shape=(1, 150, audio_dim),
                            quant_format=QuantFormat.BF16,
                            attributes={"encoder_family": "whisper_conformer", "mel_bins": 128},
                        ),
                        LayerOpSpec(
                            op_name="audio.mm_projector",
                            primitive=PrimitiveName.MXFP4_GEMM_MOE,
                            input_shape=(1, 150, audio_dim),
                            output_shape=(1, 150, h),
                            quant_format=QuantFormat.BF16,
                            attributes={"mode": "mlp_projector", "modality": "audio"},
                        ),
                    ],
                )
            )
            next_idx += 1

        offset = len(adapter_layers)
        shifted_backbone_layers = [
            layer.model_copy(update={"layer_index": layer.layer_index + offset})
            for layer in backbone_ir.layers
        ]

        return ArchetypeGraphIR(
            model_id=model.model_id,
            archetype=ArchetypeKind.MULTIMODAL_ADAPTER,
            attention_variant=backbone_ir.attention_variant,
            quant_format=model.quant_format,
            num_hidden_layers=model.num_hidden_layers,
            effective_depth=backbone_ir.effective_depth,
            num_recurrent_loops=backbone_ir.num_recurrent_loops,
            has_embed=True,
            has_lm_head=True,
            multimodal_modalities=modalities,
            backbone_archetype=backbone_kind,
            layers=adapter_layers + shifted_backbone_layers,
            required_primitives=backbone_ir.required_primitives,
            notes=[
                f"Multimodal adapter ({'+'.join(modalities)}) wrapping backbone '{backbone_kind.value}'.",
                *backbone_ir.notes,
            ],
        )
