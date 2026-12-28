# SPDX-License-Identifier: Apache-2.0
"""Universal Archetype Graph Builder (5 Archetypes + YAML Weight Mappers + Auto-Fallback)."""

from __future__ import annotations

from nki_box.archetypes.base import AbstractArchetype, ArchetypeGraphIR, LayerOpSpec, LayerSpec
from nki_box.archetypes.dense_gqa import DenseGQAArchetype
from nki_box.archetypes.detector import (
    detect_archetype,
    detect_attention_variant,
    detect_quant_format,
    infer_model_metadata,
)
from nki_box.archetypes.fallback_router import StrictNKIViolationError, audit_model_kernels
from nki_box.archetypes.hybrid_linear_ssm import HybridLinearSSMArchetype
from nki_box.archetypes.looped_recursive import LoopedRecursiveArchetype
from nki_box.archetypes.multimodal_adapter import MultimodalAdapterArchetype
from nki_box.archetypes.sparse_moe import SparseMoEArchetype
from nki_box.archetypes.yaml_mapper import (
    list_arch_specs,
    load_arch_spec,
    load_safetensors_mapped,
    map_safetensor_keys,
    match_arch_spec,
    read_safetensors_file,
)
from nki_box.contracts.archetype import ArchetypeKind

_REGISTRY: dict[ArchetypeKind, AbstractArchetype] = {
    ArchetypeKind.DENSE_GQA: DenseGQAArchetype(),
    ArchetypeKind.SPARSE_MOE: SparseMoEArchetype(),
    ArchetypeKind.HYBRID_LINEAR_SSM: HybridLinearSSMArchetype(),
    ArchetypeKind.LOOPED_RECURSIVE: LoopedRecursiveArchetype(),
    ArchetypeKind.MULTIMODAL_ADAPTER: MultimodalAdapterArchetype(),
}


def get_archetype_builder(kind: ArchetypeKind) -> AbstractArchetype:
    """Return the canonical AbstractArchetype builder for a given ArchetypeKind."""
    return _REGISTRY[kind]


__all__ = [
    "AbstractArchetype",
    "ArchetypeGraphIR",
    "DenseGQAArchetype",
    "HybridLinearSSMArchetype",
    "LayerOpSpec",
    "LayerSpec",
    "LoopedRecursiveArchetype",
    "MultimodalAdapterArchetype",
    "SparseMoEArchetype",
    "StrictNKIViolationError",
    "audit_model_kernels",
    "detect_archetype",
    "detect_attention_variant",
    "detect_quant_format",
    "get_archetype_builder",
    "infer_model_metadata",
    "list_arch_specs",
    "load_arch_spec",
    "load_safetensors_mapped",
    "map_safetensor_keys",
    "match_arch_spec",
    "read_safetensors_file",
]
