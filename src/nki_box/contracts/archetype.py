# SPDX-License-Identifier: Apache-2.0
"""Universal Archetype Engine & YAML Weight Mapper contracts (5 Canonical Archetypes)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class ArchetypeKind(StrEnum):
    DENSE_GQA = "dense_gqa"
    SPARSE_MOE = "sparse_moe"
    HYBRID_LINEAR_SSM = "hybrid_linear_ssm"
    LOOPED_RECURSIVE = "looped_recursive"
    MULTIMODAL_ADAPTER = "multimodal_adapter"


class AttentionVariant(StrEnum):
    GQA = "gqa"
    MLA = "mla"
    SLIDING_GQA = "sliding_gqa"
    LINEAR_DELTANET = "linear_deltanet"
    MAMBA2 = "mamba2"


class QuantFormat(StrEnum):
    BF16 = "bf16"
    FP16 = "fp16"
    FP8_E4M3 = "fp8_e4m3"
    MXFP8 = "mxfp8"
    MXFP4 = "mxfp4"


class QuantSpec(BaseModel):
    default: QuantFormat = QuantFormat.BF16
    block_size: int = Field(default=32, ge=1)
    scale_dtype: Literal["e8m0", "fp32", "bf16", "none"] = "none"
    nibble_order: Literal["low_first", "high_first"] = "low_first"
    kv_cache_dtype: Literal["fp8_e4m3", "bf16"] = "fp8_e4m3"
    exclude_regex: str = r"(embed|lm_head|norm|router|gate$)"


class StructureSpec(BaseModel):
    attention_variant: AttentionVariant = AttentionVariant.GQA
    moe_routing: Literal["none", "topk_softmax", "topk_sigmoid"] = "none"
    shared_expert_mode: Literal["none", "parallel_add", "gated_add"] = "none"
    norm: Literal["rmsnorm", "layernorm"] = "rmsnorm"
    activation: Literal["silu_glu", "gelu_glu", "gelu", "relu2"] = "silu_glu"
    rope: Literal["standard", "ntk", "yarn", "none"] = "standard"
    sliding_window: int | None = None
    num_recurrent_loops: int = Field(default=1, ge=1)
    multimodal_modalities: list[Literal["vision", "audio"]] = Field(default_factory=list)
    backbone_archetype: ArchetypeKind | None = None
    experimental_track: bool = False


class MatchHFSpec(BaseModel):
    model_types: list[str] = Field(default_factory=list)
    architectures_regex: str = ".*"


class QuantSuffixSpec(BaseModel):
    packed: str = ".weight_packed"
    scale: str = ".weight_scale"
    fallback_raw: str = ".weight"


class WeightMapSpec(BaseModel):
    embed: str = "model.embed_tokens.weight"
    final_norm: str = "model.norm.weight"
    lm_head: str = "lm_head.weight"
    layer_prefix: str = "model.layers.{i}"
    tensors: dict[str, str | list[str]] = Field(default_factory=dict)
    quant_suffixes: QuantSuffixSpec = Field(default_factory=QuantSuffixSpec)


class ArchSpec(BaseModel):
    id: str
    archetype: ArchetypeKind
    match_hf: MatchHFSpec = Field(default_factory=MatchHFSpec)
    quantization: QuantSpec = Field(default_factory=QuantSpec)
    structure: StructureSpec = Field(default_factory=StructureSpec)
    weights: WeightMapSpec = Field(default_factory=WeightMapSpec)


class ModelMetadata(BaseModel):
    """Canonical model dimensions extracted from HuggingFace config.json or stack spec."""

    model_id: str
    archetype: ArchetypeKind
    attention_variant: AttentionVariant = AttentionVariant.GQA
    quant_format: QuantFormat = QuantFormat.BF16
    num_hidden_layers: int = Field(ge=1)
    hidden_size: int = Field(ge=64)
    num_attention_heads: int = Field(ge=1)
    num_key_value_heads: int = Field(ge=1)
    head_dim: int = Field(default=128, ge=16)
    vocab_size: int = Field(default=128256, ge=256)
    intermediate_size: int = Field(default=14336, ge=64)
    num_routed_experts: int = Field(default=0, ge=0)
    num_shared_experts: int = Field(default=0, ge=0)
    num_experts_per_tok: int = Field(default=0, ge=0)
    num_recurrent_loops: int = Field(default=1, ge=1)
    max_position_embeddings: int = Field(default=32768, ge=512)
    tie_word_embeddings: bool = False
    weights_gib_override: float | None = None
    kv_cache_dtype: Literal["fp8_e4m3", "bf16"] = "fp8_e4m3"
