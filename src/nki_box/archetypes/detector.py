# SPDX-License-Identifier: Apache-2.0
"""HuggingFace config.json auto-detector for the 5 NKI Magic Box Archetypes."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal

from nki_box.contracts.archetype import (
    ArchetypeKind,
    AttentionVariant,
    ModelMetadata,
    QuantFormat,
)

_MULTIMODAL_ARCH_RE = re.compile(r"(VL|Vision|Omni|Audio|Llava|Pixtral|Siglip)", re.IGNORECASE)
_LOOPED_ARCH_RE = re.compile(r"(VME|VAegis|Ouro|Looped|Recursive|GlmLoop)", re.IGNORECASE)
_HYBRID_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen3_5",
        "qwen35",
        "qwen4_moe",
        "qwen4_moe_text",
        "deltanet",
        "gated_deltanet",
        "mamba",
        "mamba2",
        "nemotron_h",
        "jamba",
        "zamba",
        "hybrid_linear_ssm",
    }
)
_LOOPED_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "vme",
        "vaegis",
        "ouro",
        "looped_transformer",
        "looped_recursive",
        "glm_loop",
        "glm_loop_text",
    }
)


def _as_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    return default


def _extract_text_config(hf_config: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = hf_config.get("text_config")
    if isinstance(nested, Mapping):
        return nested
    return hf_config


def _extract_architectures(hf_config: Mapping[str, Any]) -> list[str]:
    archs = hf_config.get("architectures")
    if isinstance(archs, list):
        return [str(a) for a in archs]
    return []


def detect_archetype(hf_config: Mapping[str, Any]) -> ArchetypeKind:
    """Detect which of the 5 canonical NKI Magic Box archetypes matches a HuggingFace config.json."""
    model_type = str(hf_config.get("model_type", "")).lower()
    archs = _extract_architectures(hf_config)
    arch_joined = " ".join(archs)

    # 1. Multimodal adapter wrapping a text backbone
    if (
        "vision_config" in hf_config
        or "audio_config" in hf_config
        or "visual" in hf_config
        or any(tok in model_type for tok in ("_vl", "-vl", "vision", "omni", "audio", "multimodal"))
        or bool(_MULTIMODAL_ARCH_RE.search(arch_joined))
    ):
        return ArchetypeKind.MULTIMODAL_ADAPTER

    text_cfg = _extract_text_config(hf_config)
    text_model_type = str(text_cfg.get("model_type", model_type)).lower()

    # 2. Looped / Recursive shared-weight depth transformer (VME / VAegis / Ouro)
    loops = max(
        _as_int(text_cfg.get("num_recurrent_loops"), 1),
        _as_int(text_cfg.get("num_loops"), 1),
        _as_int(text_cfg.get("recurrent_depth"), 1),
    )
    if (
        loops > 1
        or text_model_type in _LOOPED_MODEL_TYPES
        or bool(_LOOPED_ARCH_RE.search(arch_joined))
    ):
        return ArchetypeKind.LOOPED_RECURSIVE

    # 3. Hybrid Linear Attention / SSM (Qwen3.5 Gated DeltaNet, Mamba-2, Nemotron-H)
    layer_types = str(text_cfg.get("layer_types", "")).lower()
    if (
        text_model_type in _HYBRID_MODEL_TYPES
        or "ssm_state_size" in text_cfg
        or "linear_attention_layers" in text_cfg
        or "hybrid_override_pattern" in text_cfg
        or any(tok in layer_types for tok in ("linear_attention", "deltanet", "mamba"))
    ):
        return ArchetypeKind.HYBRID_LINEAR_SSM

    # 4. Sparse MoE (Ergo, Qwen4-35B-A3B, DeepSeek-V3/R1, GLM-MoE, Mixtral)
    num_experts = max(
        _as_int(text_cfg.get("num_routed_experts"), 0),
        _as_int(text_cfg.get("n_routed_experts"), 0),
        _as_int(text_cfg.get("num_local_experts"), 0),
        _as_int(text_cfg.get("num_experts"), 0),
    )
    if (
        num_experts > 1
        or any(tok in text_model_type for tok in ("moe", "deepseek", "mixtral", "ergo"))
        or any("moe" in a.lower() or "deepseek" in a.lower() for a in archs)
    ):
        return ArchetypeKind.SPARSE_MOE

    # 5. Canonical Dense GQA / Sliding-GQA fallback
    return ArchetypeKind.DENSE_GQA


def detect_attention_variant(hf_config: Mapping[str, Any]) -> AttentionVariant:
    """Detect the exact attention/mixer variant from a HuggingFace config.json."""
    text_cfg = _extract_text_config(hf_config)
    model_type = str(text_cfg.get("model_type", hf_config.get("model_type", ""))).lower()
    layer_types = str(text_cfg.get("layer_types", "")).lower()

    if (
        "kv_lora_rank" in text_cfg
        or "q_lora_rank" in text_cfg
        or model_type in ("deepseek_v2", "deepseek_v3", "deepseek_v41", "deepseek_v41_text", "glm_loop_text", "hy_v4_flash", "bailing_hybrid")
    ):
        return AttentionVariant.MLA

    if (
        any(tok in model_type for tok in ("deltanet", "qwen3_5", "qwen35", "qwen4_moe"))
        or "deltanet" in layer_types
        or "linear_attention" in layer_types
    ):
        return AttentionVariant.LINEAR_DELTANET

    if (
        any(tok in model_type for tok in ("mamba", "nemotron_h"))
        or "ssm_state_size" in text_cfg
        or "mamba" in layer_types
    ):
        return AttentionVariant.MAMBA2

    sliding_window = text_cfg.get("sliding_window")
    if (isinstance(sliding_window, int) and sliding_window > 0) or "sliding_attention" in layer_types:
        return AttentionVariant.SLIDING_GQA

    return AttentionVariant.GQA


def detect_quant_format(hf_config: Mapping[str, Any]) -> QuantFormat:
    """Detect weight quantization format from HuggingFace quantization_config / torch_dtype."""
    qcfg = hf_config.get("quantization_config")
    if not isinstance(qcfg, Mapping):
        text_cfg = _extract_text_config(hf_config)
        qcfg = text_cfg.get("quantization_config")

    if isinstance(qcfg, Mapping):
        combined = " ".join(
            str(qcfg.get(k, "")).lower()
            for k in ("quant_method", "format", "fmt", "weight_dtype", "dtype")
        )
        if "mxfp4" in combined:
            return QuantFormat.MXFP4
        if "mxfp8" in combined:
            return QuantFormat.MXFP8
        if "fp8" in combined or "e4m3" in combined:
            return QuantFormat.FP8_E4M3

    dtype_str = str(hf_config.get("torch_dtype", "bfloat16")).lower()
    if dtype_str in ("float16", "fp16"):
        return QuantFormat.FP16
    return QuantFormat.BF16


def infer_model_metadata(hf_config: Mapping[str, Any], model_id: str) -> ModelMetadata:
    """Extract canonical ModelMetadata from a HuggingFace config.json dictionary."""
    archetype = detect_archetype(hf_config)
    attention_variant = detect_attention_variant(hf_config)
    quant_format = detect_quant_format(hf_config)
    cfg = _extract_text_config(hf_config)

    num_hidden_layers = max(
        1,
        _as_int(cfg.get("num_hidden_layers"), _as_int(cfg.get("n_layer"), 32)),
    )
    hidden_size = max(
        64,
        _as_int(cfg.get("hidden_size"), _as_int(cfg.get("n_embd"), 4096)),
    )
    num_attention_heads = max(
        1,
        _as_int(cfg.get("num_attention_heads"), _as_int(cfg.get("n_head"), 32)),
    )
    num_key_value_heads = max(
        1,
        _as_int(
            cfg.get("num_key_value_heads"),
            _as_int(cfg.get("num_kv_heads"), num_attention_heads),
        ),
    )
    default_head_dim = max(16, hidden_size // num_attention_heads)
    head_dim = max(16, _as_int(cfg.get("head_dim"), default_head_dim))
    vocab_size = max(256, _as_int(cfg.get("vocab_size"), 128256))

    num_routed_experts = max(
        0,
        _as_int(
            cfg.get("num_routed_experts"),
            _as_int(
                cfg.get("n_routed_experts"),
                _as_int(cfg.get("num_local_experts"), _as_int(cfg.get("num_experts"), 0)),
            ),
        ),
    )
    num_shared_experts = max(
        0,
        _as_int(cfg.get("num_shared_experts"), _as_int(cfg.get("n_shared_experts"), 0)),
    )
    num_experts_per_tok = max(
        0,
        _as_int(
            cfg.get("num_experts_per_tok"),
            _as_int(cfg.get("num_selected_experts"), 2 if num_routed_experts > 0 else 0),
        ),
    )

    if num_routed_experts > 0 and "moe_intermediate_size" in cfg:
        intermediate_size = max(64, _as_int(cfg.get("moe_intermediate_size"), hidden_size))
    else:
        intermediate_size = max(64, _as_int(cfg.get("intermediate_size"), hidden_size * 4))

    num_recurrent_loops = max(
        1,
        _as_int(
            cfg.get("num_recurrent_loops"),
            _as_int(cfg.get("num_loops"), _as_int(cfg.get("recurrent_depth"), 1)),
        ),
    )
    max_position_embeddings = max(
        512,
        _as_int(cfg.get("max_position_embeddings"), _as_int(cfg.get("max_seq_len"), 32768)),
    )
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))

    raw_kv_dtype = str(cfg.get("kv_cache_dtype", "")).lower()
    kv_cache_dtype: Literal["fp8_e4m3", "bf16"] = (
        "bf16" if raw_kv_dtype == "bf16" else "fp8_e4m3"
    )

    return ModelMetadata(
        model_id=model_id,
        archetype=archetype,
        attention_variant=attention_variant,
        quant_format=quant_format,
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        intermediate_size=intermediate_size,
        num_routed_experts=num_routed_experts,
        num_shared_experts=num_shared_experts,
        num_experts_per_tok=num_experts_per_tok,
        num_recurrent_loops=num_recurrent_loops,
        max_position_embeddings=max_position_embeddings,
        tie_word_embeddings=tie_word_embeddings,
        kv_cache_dtype=kv_cache_dtype,
    )
