# SPDX-License-Identifier: Apache-2.0
"""Base IR contracts and abstract interface for the 5 Canonical NKI Magic Box Archetypes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

from nki_box.contracts.archetype import (
    ArchetypeKind,
    ArchSpec,
    AttentionVariant,
    ModelMetadata,
    QuantFormat,
)
from nki_box.contracts.kernel import PrimitiveName


class LayerOpSpec(BaseModel):
    """Single canonical operator node inside a transformer or adapter layer."""

    op_name: str
    primitive: PrimitiveName
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    quant_format: QuantFormat
    attributes: dict[str, Any] = Field(default_factory=dict)


class LayerSpec(BaseModel):
    """Canonical layer specification in the ArchetypeGraphIR."""

    layer_index: int = Field(ge=0)
    layer_type: str
    attention_variant: AttentionVariant
    ops: list[LayerOpSpec]
    recurrent_loop_count: int = Field(default=1, ge=1)
    is_shared_weight_loop: bool = False
    experimental: bool = False


class ArchetypeGraphIR(BaseModel):
    """Hardware-agnostic compiled archetype graph IR lowered to the 5 NKI primitives."""

    model_id: str
    archetype: ArchetypeKind
    attention_variant: AttentionVariant
    quant_format: QuantFormat
    num_hidden_layers: int = Field(ge=1)
    effective_depth: int = Field(ge=1)
    num_recurrent_loops: int = Field(default=1, ge=1)
    has_embed: bool = True
    has_lm_head: bool = True
    multimodal_modalities: list[Literal["vision", "audio"]] = Field(default_factory=list)
    backbone_archetype: ArchetypeKind | None = None
    layers: list[LayerSpec]
    required_primitives: list[PrimitiveName]
    notes: list[str] = Field(default_factory=list)


class AbstractArchetype(ABC):
    """Abstract base builder implemented by each of the 5 canonical archetypes."""

    archetype_kind: ClassVar[ArchetypeKind]

    def validate_model(self, model: ModelMetadata) -> None:
        """Validate core model dimensions shared by all transformer archetypes."""
        if model.num_attention_heads % model.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({model.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({model.num_key_value_heads}) for model '{model.model_id}'"
            )

    @abstractmethod
    def required_primitives(
        self,
        model: ModelMetadata,
        spec: ArchSpec | None = None,
    ) -> list[PrimitiveName]:
        """Return ordered unique NKI primitives required by this archetype."""

    @abstractmethod
    def build_graph(
        self,
        model: ModelMetadata,
        spec: ArchSpec | None = None,
        *,
        enable_ssm_experimental: bool = False,
    ) -> ArchetypeGraphIR:
        """Lower ModelMetadata (+ optional ArchSpec) into an ArchetypeGraphIR."""
