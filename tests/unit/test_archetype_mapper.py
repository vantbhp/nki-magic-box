# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the 5 Universal Archetypes, 8 YAML Mappers, HF Auto-Detector, and Kernel Auditor."""

from __future__ import annotations

from pathlib import Path

import pytest

from nki_box.archetypes import (
    DenseGQAArchetype,
    HybridLinearSSMArchetype,
    LoopedRecursiveArchetype,
    MultimodalAdapterArchetype,
    SparseMoEArchetype,
    StrictNKIViolationError,
    audit_model_kernels,
    detect_archetype,
    detect_attention_variant,
    detect_quant_format,
    get_archetype_builder,
    infer_model_metadata,
    list_arch_specs,
    load_arch_spec,
    map_safetensor_keys,
    match_arch_spec,
)
from nki_box.contracts.archetype import (
    ArchetypeKind,
    AttentionVariant,
    ModelMetadata,
    QuantFormat,
)
from nki_box.contracts.hardware import load_hardware_profile
from nki_box.contracts.kernel import (
    ExecBackend,
    FallbackReason,
    KernelPolicy,
    PrimitiveName,
)

EXPECTED_YAML_IDS: tuple[str, ...] = (
    "deepseek_v3_mla",
    "deepseek_v41_flash_1214",
    "ergo_1_1t_mxfp4",
    "glm_5_4_loop_moe",
    "glm_moe",
    "hy41_flash_moe",
    "ling_3_3_flash_moe",
    "llama3_dense_gqa",
    "looped_vme_vaegis",
    "muse_glimmer_1_5_30b",
    "nemochonk_nano_95b_a7b",
    "nemotron_cascade3_30b_a3b",
    "qwen35_deltanet",
    "qwen4_35b_a3b",
    "qwen_vl_audio",
)


# --- 1. All 15 YAML Mappers & SPDX Compliance ---


def test_all_fifteen_yaml_mappers_load_and_have_spdx_header() -> None:
    available = list_arch_specs()
    assert tuple(available) == EXPECTED_YAML_IDS

    archetypes_dir = Path(__file__).resolve().parents[2] / "configs" / "archetypes"
    for spec_id in EXPECTED_YAML_IDS:
        yaml_path = archetypes_dir / f"{spec_id}.yaml"
        first_line = yaml_path.read_text(encoding="utf-8").splitlines()[0]
        assert first_line == "# SPDX-License-Identifier: Apache-2.0"

        spec_by_id = load_arch_spec(spec_id)
        spec_by_path = load_arch_spec(yaml_path)
        assert spec_by_id == spec_by_path
        assert spec_by_id.id == spec_id
        assert len(spec_by_id.weights.tensors) > 0


# --- 2. All 5 Archetype Builders ---


def test_dense_gqa_archetype_builder() -> None:
    spec = load_arch_spec("llama3_dense_gqa")
    model = ModelMetadata(
        model_id="Workhorse-70B-FP8",
        archetype=ArchetypeKind.DENSE_GQA,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=4,
        hidden_size=8192,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=28672,
    )
    ir = DenseGQAArchetype().build_graph(model, spec)
    assert ir.archetype == ArchetypeKind.DENSE_GQA
    assert ir.attention_variant == AttentionVariant.GQA
    assert len(ir.layers) == 4
    assert ir.effective_depth == 4
    assert PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV in ir.required_primitives
    assert PrimitiveName.LINEAR_SSM_DECODE not in ir.required_primitives


def test_sparse_moe_archetype_supports_both_gqa_and_mla() -> None:
    builder = SparseMoEArchetype()

    # GQA MoE (Amazon-FMR/Ergo MXFP4)
    ergo_spec = load_arch_spec("ergo_1_1t_mxfp4")
    ergo_model = ModelMetadata(
        model_id="Amazon-FMR/Ergo",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.MXFP4,
        num_hidden_layers=4,
        hidden_size=8192,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=2712,
        num_routed_experts=256,
        num_shared_experts=1,
        num_experts_per_tok=8,
    )
    ergo_ir = builder.build_graph(ergo_model, ergo_spec)
    assert ergo_ir.archetype == ArchetypeKind.SPARSE_MOE
    assert ergo_ir.attention_variant == AttentionVariant.GQA
    assert ergo_ir.layers[0].layer_type == "sparse_moe_gqa"
    assert ergo_ir.layers[0].ops[1].attributes["mla_absorption"] is False
    assert ergo_ir.layers[0].ops[3].attributes["num_routed_experts"] == 256

    # MLA MoE (DeepSeek-V3 FP8)
    ds_spec = load_arch_spec("deepseek_v3_mla")
    ds_model = ModelMetadata(
        model_id="DeepSeek-V3",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.MLA,
        quant_format=QuantFormat.FP8_E4M3,
        num_hidden_layers=4,
        hidden_size=7168,
        num_attention_heads=128,
        num_key_value_heads=128,
        head_dim=128,
        intermediate_size=1952,
        num_routed_experts=256,
        num_shared_experts=1,
        num_experts_per_tok=8,
    )
    ds_ir = builder.build_graph(ds_model, ds_spec)
    assert ds_ir.archetype == ArchetypeKind.SPARSE_MOE
    assert ds_ir.attention_variant == AttentionVariant.MLA
    assert ds_ir.layers[0].layer_type == "sparse_moe_mla"
    assert ds_ir.layers[0].ops[1].attributes["mla_absorption"] is True
    assert ds_ir.layers[0].ops[1].attributes["kv_lora_rank"] == 512


def test_hybrid_linear_ssm_archetype_respects_experimental_flag() -> None:
    spec = load_arch_spec("qwen35_deltanet")
    model = ModelMetadata(
        model_id="Qwen3.5-DeltaNet",
        archetype=ArchetypeKind.HYBRID_LINEAR_SSM,
        attention_variant=AttentionVariant.LINEAR_DELTANET,
        quant_format=QuantFormat.BF16,
        num_hidden_layers=8,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=14336,
    )
    builder = HybridLinearSSMArchetype()
    ir_disabled = builder.build_graph(model, spec, enable_ssm_experimental=False)
    ir_enabled = builder.build_graph(model, spec, enable_ssm_experimental=True)

    assert PrimitiveName.LINEAR_SSM_DECODE in ir_disabled.required_primitives
    assert sum(1 for layer in ir_disabled.layers if layer.experimental) == 6
    assert sum(1 for layer in ir_disabled.layers if not layer.experimental) == 2
    assert ir_disabled.layers[0].ops[1].attributes["experimental_enabled"] is False
    assert ir_enabled.layers[0].ops[1].attributes["experimental_enabled"] is True
    assert "DISABLED" in ir_disabled.notes[0]
    assert "ENABLED" in ir_enabled.notes[0]


def test_looped_recursive_archetype_depth_loops() -> None:
    spec = load_arch_spec("looped_vme_vaegis")
    model = ModelMetadata(
        model_id="VAegis-Looped-4x",
        archetype=ArchetypeKind.LOOPED_RECURSIVE,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.BF16,
        num_hidden_layers=8,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        intermediate_size=8192,
        num_recurrent_loops=4,
    )
    ir = LoopedRecursiveArchetype().build_graph(model, spec)
    assert ir.archetype == ArchetypeKind.LOOPED_RECURSIVE
    assert ir.num_hidden_layers == 8
    assert ir.num_recurrent_loops == 4
    assert ir.effective_depth == 32
    assert len(ir.layers) == 8
    assert all(layer.is_shared_weight_loop and layer.recurrent_loop_count == 4 for layer in ir.layers)


@pytest.mark.parametrize(
    ("backbone_kind", "extra_kwargs"),
    [
        (ArchetypeKind.DENSE_GQA, {}),
        (
            ArchetypeKind.SPARSE_MOE,
            {"num_routed_experts": 16, "num_shared_experts": 1, "num_experts_per_tok": 2},
        ),
        (
            ArchetypeKind.HYBRID_LINEAR_SSM,
            {"attention_variant": AttentionVariant.LINEAR_DELTANET},
        ),
        (ArchetypeKind.LOOPED_RECURSIVE, {"num_recurrent_loops": 3}),
    ],
)
def test_multimodal_adapter_wraps_all_four_backbones(
    backbone_kind: ArchetypeKind,
    extra_kwargs: dict[str, object],
) -> None:
    base_spec = load_arch_spec("qwen_vl_audio")
    attn_var = extra_kwargs.get("attention_variant", AttentionVariant.GQA)
    assert isinstance(attn_var, AttentionVariant)
    custom_spec = base_spec.model_copy(
        update={
            "structure": base_spec.structure.model_copy(
                update={
                    "backbone_archetype": backbone_kind,
                    "attention_variant": attn_var,
                }
            )
        }
    )
    model_fields: dict[str, object] = {
        "model_id": f"Omni-{backbone_kind.value}",
        "archetype": ArchetypeKind.MULTIMODAL_ADAPTER,
        "attention_variant": attn_var,
        "quant_format": QuantFormat.BF16,
        "num_hidden_layers": 4,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 8192,
        **{k: v for k, v in extra_kwargs.items() if k != "attention_variant"},
    }
    model = ModelMetadata.model_validate(model_fields)
    ir = MultimodalAdapterArchetype().build_graph(model, custom_spec)
    assert ir.archetype == ArchetypeKind.MULTIMODAL_ADAPTER
    assert ir.backbone_archetype == backbone_kind
    assert ir.multimodal_modalities == ["vision", "audio"]
    # 2 adapter layers (vision + audio) + 4 backbone layers
    assert len(ir.layers) == 6
    assert ir.layers[0].layer_type == "vision_encoder_projector"
    assert ir.layers[1].layer_type == "audio_encoder_projector"
    assert get_archetype_builder(ArchetypeKind.MULTIMODAL_ADAPTER).archetype_kind == ArchetypeKind.MULTIMODAL_ADAPTER


# --- 3. HuggingFace config.json Auto-Detection ---


@pytest.mark.parametrize(
    ("hf_cfg", "expected_arch", "expected_attn", "expected_quant", "expected_yaml_id"),
    [
        (
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "num_hidden_layers": 80,
                "hidden_size": 8192,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "intermediate_size": 28672,
                "quantization_config": {"quant_method": "fp8"},
            },
            ArchetypeKind.DENSE_GQA,
            AttentionVariant.GQA,
            QuantFormat.FP8_E4M3,
            "llama3_dense_gqa",
        ),
        (
            {
                "model_type": "ergo_moe",
                "architectures": ["ErgoMoeForCausalLM"],
                "num_hidden_layers": 64,
                "hidden_size": 8192,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "num_routed_experts": 256,
                "num_shared_experts": 1,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2712,
                "quantization_config": {"quant_method": "mxfp4"},
            },
            ArchetypeKind.SPARSE_MOE,
            AttentionVariant.GQA,
            QuantFormat.MXFP4,
            "ergo_1_1t_mxfp4",
        ),
        (
            {
                "model_type": "deepseek_v3",
                "architectures": ["DeepseekV3ForCausalLM"],
                "num_hidden_layers": 61,
                "hidden_size": 7168,
                "num_attention_heads": 128,
                "num_key_value_heads": 128,
                "kv_lora_rank": 512,
                "q_lora_rank": 1536,
                "n_routed_experts": 256,
                "n_shared_experts": 1,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048,
                "quantization_config": {"quant_method": "fp8"},
            },
            ArchetypeKind.SPARSE_MOE,
            AttentionVariant.MLA,
            QuantFormat.FP8_E4M3,
            "deepseek_v3_mla",
        ),
        (
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForCausalLM"],
                "num_hidden_layers": 32,
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            },
            ArchetypeKind.HYBRID_LINEAR_SSM,
            AttentionVariant.LINEAR_DELTANET,
            QuantFormat.BF16,
            "qwen35_deltanet",
        ),
        (
            {
                "model_type": "vaegis",
                "architectures": ["VAegisLoopedForCausalLM"],
                "num_hidden_layers": 12,
                "hidden_size": 2048,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "num_recurrent_loops": 4,
            },
            ArchetypeKind.LOOPED_RECURSIVE,
            AttentionVariant.GQA,
            QuantFormat.BF16,
            "looped_vme_vaegis",
        ),
        (
            {
                "model_type": "qwen2_5_omni",
                "architectures": ["Qwen2_5OmniForConditionalGeneration"],
                "vision_config": {"hidden_size": 1152},
                "audio_config": {"hidden_size": 1280},
                "text_config": {
                    "num_hidden_layers": 28,
                    "hidden_size": 3584,
                    "num_attention_heads": 28,
                    "num_key_value_heads": 4,
                },
            },
            ArchetypeKind.MULTIMODAL_ADAPTER,
            AttentionVariant.GQA,
            QuantFormat.BF16,
            "qwen_vl_audio",
        ),
    ],
)
def test_hf_config_auto_detection_and_metadata_inference(
    hf_cfg: dict[str, object],
    expected_arch: ArchetypeKind,
    expected_attn: AttentionVariant,
    expected_quant: QuantFormat,
    expected_yaml_id: str,
) -> None:
    assert detect_archetype(hf_cfg) == expected_arch
    assert detect_attention_variant(hf_cfg) == expected_attn
    assert detect_quant_format(hf_cfg) == expected_quant

    meta = infer_model_metadata(hf_cfg, model_id=f"test/{expected_yaml_id}")
    assert meta.archetype == expected_arch
    assert meta.attention_variant == expected_attn
    assert meta.quant_format == expected_quant

    matched = match_arch_spec(hf_cfg)
    assert matched is not None
    assert matched.id == expected_yaml_id


# --- 4. Safetensor Key Remapping & Unmapped Tensor Error Reporting ---


def test_map_safetensor_keys_mxfp4_and_unmapped_diff() -> None:
    spec = load_arch_spec("ergo_1_1t_mxfp4")
    raw_keys = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight_packed",
        "model.layers.0.mlp.experts.0.gate_proj.weight_scale",
        "model.layers.0.mlp.experts.1.down_proj.weight_packed",
        "model.layers.0.mlp.experts.1.down_proj.weight_scale",
        "model.layers.0.mlp.shared_expert.up_proj.weight",
        "model.layers.0.unexpected_rogue_tensor.weight",
        "rogue.global.extra_bias",
    ]
    mapped, unmapped = map_safetensor_keys(spec, raw_keys, num_layers=1, num_experts=2)

    assert mapped["embed"] == "model.embed_tokens.weight"
    assert mapped["lm_head"] == "lm_head.weight"
    assert (
        mapped["layers.0.experts.0.expert_gate_proj.packed"]
        == "model.layers.0.mlp.experts.0.gate_proj.weight_packed"
    )
    assert (
        mapped["layers.0.experts.0.expert_gate_proj.scale"]
        == "model.layers.0.mlp.experts.0.gate_proj.weight_scale"
    )
    assert (
        mapped["layers.0.shared_up_proj.weight"]
        == "model.layers.0.mlp.shared_expert.up_proj.weight"
    )
    assert unmapped == [
        "model.layers.0.unexpected_rogue_tensor.weight",
        "rogue.global.extra_bias",
    ]


def test_map_safetensor_keys_multimodal_and_list_templates() -> None:
    vl_spec = load_arch_spec("qwen_vl_audio")
    vl_keys = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "visual.patch_embed.proj.weight",
        "visual.merger.mlp.weight",
        "audio_tower.conv1.weight",
        "audio_tower.proj.weight",
        "model.layers.0.self_attn.q_proj.weight",
    ]
    vl_mapped, vl_unmapped = map_safetensor_keys(vl_spec, vl_keys, num_layers=1, num_experts=0)
    assert vl_unmapped == []
    assert vl_mapped["global.vision_patch_embed.weight"] == "visual.patch_embed.proj.weight"
    assert vl_mapped["global.audio_projector.weight"] == "audio_tower.proj.weight"

    ssm_spec = load_arch_spec("qwen35_deltanet")
    ssm_keys = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.layers.0.linear_attn.q_proj.weight",
        "model.layers.0.linear_attn.k_proj.weight",
        "model.layers.0.linear_attn.v_proj.weight",
        "model.layers.0.linear_attn.a_proj.weight",
        "model.layers.0.linear_attn.b_proj.weight",
        "model.layers.0.linear_attn.o_proj.weight",
    ]
    ssm_mapped, ssm_unmapped = map_safetensor_keys(ssm_spec, ssm_keys, num_layers=1, num_experts=0)
    assert ssm_unmapped == []
    assert ssm_mapped["layers.0.deltanet_qkv.0.weight"] == "model.layers.0.linear_attn.q_proj.weight"
    assert ssm_mapped["layers.0.deltanet_ab.1.weight"] == "model.layers.0.linear_attn.b_proj.weight"


# --- 5. Kernel Dispatch Audit: trn2 vs trn3 MXFP4, SSM Isolation, --strict-nki ---


def test_trn2_vs_trn3_vs_trn1_mxfp4_dispatch_audit() -> None:
    ergo = ModelMetadata(
        model_id="Amazon-FMR/Ergo",
        archetype=ArchetypeKind.SPARSE_MOE,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.MXFP4,
        num_hidden_layers=64,
        hidden_size=8192,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        num_routed_experts=256,
        num_shared_experts=1,
        num_experts_per_tok=8,
    )

    hw_trn2 = load_hardware_profile("trn2_48xlarge")
    hw_trn3 = load_hardware_profile("trn3_profile")
    hw_trn1 = load_hardware_profile("trn1_2xlarge")

    # trn2: custom N-Pair + Dual-256 SBUF LUT / u32 ALU NKI kernel, 0 fallbacks
    rep_trn2 = audit_model_kernels(ergo, hw_trn2, policy=KernelPolicy.NKI_STRICT)
    gemm_trn2 = next(r for r in rep_trn2.records if r.primitive == PrimitiveName.MXFP4_GEMM_MOE)
    assert gemm_trn2.actual_backend == ExecBackend.NKI_TRN2_CUSTOM
    assert gemm_trn2.fallback_reason == FallbackReason.NONE
    assert rep_trn2.fallback_op_count == 0

    # trn3: native hardware nisa.nc_matmul_mx dispatch, 0 fallbacks
    rep_trn3 = audit_model_kernels(ergo, hw_trn3, policy=KernelPolicy.NKI_STRICT)
    gemm_trn3 = next(r for r in rep_trn3.records if r.primitive == PrimitiveName.MXFP4_GEMM_MOE)
    assert gemm_trn3.actual_backend == ExecBackend.NKI_TRN3_HW_MX
    assert gemm_trn3.fallback_reason == FallbackReason.NONE
    assert rep_trn3.fallback_op_count == 0

    # trn1: transparent fallback under NKI_FIRST, raises StrictNKIViolationError under NKI_STRICT
    rep_trn1 = audit_model_kernels(ergo, hw_trn1, policy=KernelPolicy.NKI_FIRST)
    gemm_trn1 = next(r for r in rep_trn1.records if r.primitive == PrimitiveName.MXFP4_GEMM_MOE)
    assert gemm_trn1.actual_backend == ExecBackend.FALLBACK_TORCH_NEURON
    assert gemm_trn1.fallback_reason == FallbackReason.SILICON_UNSUPPORTED
    assert rep_trn1.fallback_op_count >= 1

    with pytest.raises(StrictNKIViolationError) as exc_info:
        audit_model_kernels(ergo, hw_trn1, policy=KernelPolicy.NKI_STRICT)
    assert exc_info.value.report.has_strict_violations


def test_ssm_experimental_isolation_and_strict_nki_violation() -> None:
    hw_trn2 = load_hardware_profile("trn2_48xlarge")
    hw_trn1 = load_hardware_profile("trn1_2xlarge")
    qwen35 = ModelMetadata(
        model_id="Qwen3.5-DeltaNet",
        archetype=ArchetypeKind.HYBRID_LINEAR_SSM,
        attention_variant=AttentionVariant.LINEAR_DELTANET,
        quant_format=QuantFormat.BF16,
        num_hidden_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        kv_cache_dtype="bf16",
    )

    # Default (enable_ssm_experimental=False): transparent TorchNeuron fallback with EXPERIMENTAL_DISABLED
    rep_off = audit_model_kernels(
        qwen35, hw_trn2, policy=KernelPolicy.NKI_FIRST, enable_ssm_experimental=False
    )
    ssm_rec_off = next(r for r in rep_off.records if r.primitive == PrimitiveName.LINEAR_SSM_DECODE)
    assert ssm_rec_off.actual_backend == ExecBackend.FALLBACK_TORCH_NEURON
    assert ssm_rec_off.fallback_reason == FallbackReason.EXPERIMENTAL_DISABLED
    assert rep_off.fallback_op_count == 1

    # Strict NKI + experimental disabled => MUST raise StrictNKIViolationError
    with pytest.raises(StrictNKIViolationError) as exc_info:
        audit_model_kernels(
            qwen35, hw_trn2, policy=KernelPolicy.NKI_STRICT, enable_ssm_experimental=False
        )
    assert "linear_ssm_decode" in str(exc_info.value)

    # Experimental enabled on trn2 => all 5 primitives dispatched to NKI cleanly under NKI_STRICT
    rep_on = audit_model_kernels(
        qwen35, hw_trn2, policy=KernelPolicy.NKI_STRICT, enable_ssm_experimental=True
    )
    assert len(rep_on.records) == 5
    assert rep_on.nki_op_count == 5
    assert rep_on.fallback_op_count == 0
    ssm_rec_on = next(r for r in rep_on.records if r.primitive == PrimitiveName.LINEAR_SSM_DECODE)
    assert ssm_rec_on.actual_backend == ExecBackend.NKI_TRN2_CUSTOM

    # Experimental enabled on trn1 => falls back cleanly with SILICON_UNSUPPORTED (no dma_transpose)
    rep_trn1 = audit_model_kernels(
        qwen35, hw_trn1, policy=KernelPolicy.NKI_FIRST, enable_ssm_experimental=True
    )
    ssm_trn1 = next(r for r in rep_trn1.records if r.primitive == PrimitiveName.LINEAR_SSM_DECODE)
    assert ssm_trn1.actual_backend == ExecBackend.FALLBACK_TORCH_NEURON
    assert ssm_trn1.fallback_reason == FallbackReason.SILICON_UNSUPPORTED


def test_shape_unaligned_and_fallback_only_policy() -> None:
    hw_trn2 = load_hardware_profile("trn2_48xlarge")
    unaligned = ModelMetadata(
        model_id="Weird-Hidden-4000",
        archetype=ArchetypeKind.DENSE_GQA,
        attention_variant=AttentionVariant.GQA,
        quant_format=QuantFormat.BF16,
        num_hidden_layers=16,
        hidden_size=4000,  # Not divisible by 128
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
    )
    rep = audit_model_kernels(unaligned, hw_trn2, policy=KernelPolicy.NKI_FIRST)
    gemm_rec = next(r for r in rep.records if r.primitive == PrimitiveName.MXFP4_GEMM_MOE)
    assert gemm_rec.fallback_reason == FallbackReason.SHAPE_TILE_UNALIGNED

    rep_forced = audit_model_kernels(unaligned, hw_trn2, policy=KernelPolicy.FALLBACK_ONLY)
    assert rep_forced.nki_op_count == 0
    assert all(r.fallback_reason == FallbackReason.USER_FORCED_FALLBACK for r in rep_forced.records)


def test_dec_2026_hf_trending_models_auto_detect_and_match_yaml() -> None:
    """Verify live Dec 28, 2026 HuggingFace Trending config.json structures match our 5 archetypes."""
    live_configs: list[tuple[dict[str, object], ArchetypeKind, AttentionVariant, str]] = [
        (
            {
                "model_type": "glm_loop_text",
                "architectures": ["GlmLoopForConditionalGeneration"],
                "num_hidden_layers": 78,
                "hidden_size": 6144,
                "num_attention_heads": 64,
                "num_key_value_heads": 64,
                "n_routed_experts": 256,
                "kv_lora_rank": 512,
                "quantization_config": {"quant_method": "mxfp8"},
            },
            ArchetypeKind.LOOPED_RECURSIVE,
            AttentionVariant.MLA,
            "glm_5_4_loop_moe",
        ),
        (
            {
                "model_type": "deepseek_v41_text",
                "architectures": ["DeepseekV41ForCausalLM"],
                "num_hidden_layers": 40,
                "hidden_size": 5120,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "n_routed_experts": 384,
                "quantization_config": {"quant_method": "fp8"},
            },
            ArchetypeKind.SPARSE_MOE,
            AttentionVariant.MLA,
            "deepseek_v41_flash_1214",
        ),
        (
            {
                "model_type": "qwen4_moe_text",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "num_experts": 256,
                "layer_types": ["linear_attention"] * 30 + ["full_attention"] * 10,
            },
            ArchetypeKind.HYBRID_LINEAR_SSM,
            AttentionVariant.LINEAR_DELTANET,
            "qwen4_35b_a3b",
        ),
        (
            {
                "model_type": "muse_glimmer_text",
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "vision_config": {"hidden_size": 1152},
                "num_hidden_layers": 52,
                "hidden_size": 6656,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "layer_types": ["sliding_attention"] * 39 + ["full_attention"] * 13,
            },
            ArchetypeKind.MULTIMODAL_ADAPTER,
            AttentionVariant.SLIDING_GQA,
            "muse_glimmer_1_5_30b",
        ),
        (
            {
                "model_type": "nemotron_h",
                "architectures": ["NemotronHForCausalLM"],
                "num_hidden_layers": 52,
                "hidden_size": 2688,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "n_routed_experts": 128,
                "hybrid_override_pattern": "MEMEM*EMEMEM",
            },
            ArchetypeKind.HYBRID_LINEAR_SSM,
            AttentionVariant.MAMBA2,
            "nemotron_cascade3_30b_a3b",
        ),
    ]
    for cfg, exp_arch, exp_attn, exp_yaml_id in live_configs:
        assert detect_archetype(cfg) == exp_arch
        assert detect_attention_variant(cfg) == exp_attn
        matched = match_arch_spec(cfg)
        assert matched is not None
        assert matched.id == exp_yaml_id
