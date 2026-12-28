# SPDX-License-Identifier: Apache-2.0
"""End-to-end 1-layer Amazon-FMR/Ergo MXFP4 vertical slice (.safetensors -> mapper -> nki.simulate)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from numpy.typing import NDArray
from safetensors.numpy import save_file as save_safetensors

from nki_box.archetypes import (
    SparseMoEArchetype,
    infer_model_metadata,
    load_safetensors_mapped,
    match_arch_spec,
)
from nki_box.contracts.archetype import ArchetypeKind, AttentionVariant, QuantFormat
from nki_box.contracts.kernel import AllocatorMode, DequantMode
from nki_box.kernels.attn import (
    get_flash_attn_gqa_nki_kernel,
    reference_flash_attn_gqa_split_kv,
    simulate_flash_attn_gqa,
)
from nki_box.kernels.dispatch import is_nki_kernel_instance
from nki_box.kernels.mxfp4 import (
    dequantize_mxfp4,
    get_trn2_mxfp4_nki_kernel,
    quantize_to_mxfp4,
    reference_mxfp4_moe_gemm,
    simulate_trn2_mxfp4_gemm,
)
from nki_box.kernels.norm_quant import (
    get_fused_rmsnorm_quant_nki_kernel,
    reference_fused_rmsnorm_quant,
    simulate_fused_rmsnorm_quant,
)

# Scaled-down dimensions preserving 100% of the Amazon-FMR/Ergo MXFP4 tensor schema
# (configs/archetypes/ergo_1_1t_mxfp4.yaml): GQA attention + routed MXFP4 experts + shared expert.
ERGO_SLICE_HF_CONFIG: dict[str, Any] = {
    "model_type": "ergo_moe",
    "architectures": ["ErgoMoeForCausalLM"],
    "num_hidden_layers": 1,
    "hidden_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "vocab_size": 256,
    "moe_intermediate_size": 128,
    "num_routed_experts": 4,
    "num_shared_experts": 1,
    "num_experts_per_tok": 2,
    "max_position_embeddings": 1024,
    "quantization_config": {"quant_method": "mxfp4", "block_size": 32},
}


def _silu(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(x / (1.0 + np.exp(-x)), dtype=np.float64)


def _write_ergo_layer0_safetensors(path: Path, *, seed: int = 2026) -> Path:
    """Create a genuine `.safetensors` checkpoint following exact `Amazon-FMR/Ergo` MXFP4 keys."""
    rng = np.random.default_rng(seed)
    h = int(ERGO_SLICE_HF_CONFIG["hidden_size"])
    n_heads = int(ERGO_SLICE_HF_CONFIG["num_attention_heads"])
    n_kv_heads = int(ERGO_SLICE_HF_CONFIG["num_key_value_heads"])
    head_dim = int(ERGO_SLICE_HF_CONFIG["head_dim"])
    inter = int(ERGO_SLICE_HF_CONFIG["moe_intermediate_size"])
    vocab = int(ERGO_SLICE_HF_CONFIG["vocab_size"])
    num_experts = int(ERGO_SLICE_HF_CONFIG["num_routed_experts"])

    # Realistic Xavier scaling (1 / sqrt(hidden_size)) so residual & SwiGLU activations stay O(1)
    scale_w = float(1.0 / np.sqrt(h))
    tensors: dict[str, NDArray[Any]] = {
        "model.embed_tokens.weight": rng.normal(0.0, scale_w, size=(vocab, h)).astype(np.float32),
        "model.norm.weight": rng.uniform(0.85, 1.15, size=(h,)).astype(np.float32),
        "lm_head.weight": rng.normal(0.0, scale_w, size=(vocab, h)).astype(np.float32),
        "model.layers.0.input_layernorm.weight": rng.uniform(0.85, 1.15, size=(h,)).astype(
            np.float32
        ),
        "model.layers.0.post_attention_layernorm.weight": rng.uniform(0.85, 1.15, size=(h,)).astype(
            np.float32
        ),
        # Attention projections & router are excluded from MXFP4 per ergo_1_1t_mxfp4.yaml
        "model.layers.0.self_attn.q_proj.weight": rng.normal(
            0.0, scale_w, size=(n_heads * head_dim, h)
        ).astype(np.float32),
        "model.layers.0.self_attn.k_proj.weight": rng.normal(
            0.0, scale_w, size=(n_kv_heads * head_dim, h)
        ).astype(np.float32),
        "model.layers.0.self_attn.v_proj.weight": rng.normal(
            0.0, scale_w, size=(n_kv_heads * head_dim, h)
        ).astype(np.float32),
        "model.layers.0.self_attn.o_proj.weight": rng.normal(
            0.0, scale_w, size=(h, n_heads * head_dim)
        ).astype(np.float32),
        "model.layers.0.mlp.gate.weight": rng.normal(0.0, scale_w, size=(num_experts, h)).astype(
            np.float32
        ),
        # Shared expert stays unquantized per exclude_regex
        "model.layers.0.mlp.shared_expert.gate_proj.weight": rng.normal(
            0.0, scale_w, size=(inter, h)
        ).astype(np.float32),
        "model.layers.0.mlp.shared_expert.up_proj.weight": rng.normal(
            0.0, scale_w, size=(inter, h)
        ).astype(np.float32),
        "model.layers.0.mlp.shared_expert.down_proj.weight": rng.normal(
            0.0, scale_w, size=(h, inter)
        ).astype(np.float32),
    }

    # Routed MoE experts stored as genuine OCP MXFP4 E2M1 packed bytes + E8M0 block-32 scales
    # Weight orientation: [K, N] matching N-Pair pre-packing expected by trn2_fused_moe_gemm
    for e in range(num_experts):
        for proj_name, shape in (
            ("gate_proj", (h, inter)),
            ("up_proj", (h, inter)),
            ("down_proj", (inter, h)),
        ):
            w_fp32 = rng.normal(0.0, scale_w, size=shape).astype(np.float32)
            mx = quantize_to_mxfp4(w_fp32, block_size=32, scale_axis=0, pack_layout="npair")
            prefix = f"model.layers.0.mlp.experts.{e}.{proj_name}"
            tensors[f"{prefix}.weight_packed"] = mx.packed
            tensors[f"{prefix}.weight_scale"] = mx.scales

    save_safetensors(tensors, str(path))
    return path


def _golden_ergo_decode_layer_fp64(
    hidden_in: NDArray[np.float32],
    k_cache_prefix: NDArray[np.float32],
    v_cache_prefix: NDArray[np.float32],
    mapped: dict[str, NDArray[Any]],
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    top_k: int,
    eps: float = 1e-6,
) -> NDArray[np.float32]:
    """Independent FP64/FP32 golden reference for 1 Amazon-FMR/Ergo MXFP4 decode layer."""
    x = hidden_in.astype(np.float64)  # [1, H]

    # 1. Input RMSNorm
    in_w = mapped["layers.0.input_norm"].astype(np.float64)
    rms1 = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    h1 = x * rms1 * in_w

    # 2. GQA attention projections + KV append + causal GQA attention + O projection
    q = (h1 @ mapped["layers.0.q_proj.weight"].astype(np.float64).T).reshape(1, 1, num_heads, head_dim)
    k_new = (h1 @ mapped["layers.0.k_proj.weight"].astype(np.float64).T).reshape(
        1, 1, num_kv_heads, head_dim
    )
    v_new = (h1 @ mapped["layers.0.v_proj.weight"].astype(np.float64).T).reshape(
        1, 1, num_kv_heads, head_dim
    )
    q_bhsd = np.transpose(q, (0, 2, 1, 3))  # [1, H_q, 1, D]
    k_full = np.concatenate([k_cache_prefix.astype(np.float64), np.transpose(k_new, (0, 2, 1, 3))], axis=2)
    v_full = np.concatenate([v_cache_prefix.astype(np.float64), np.transpose(v_new, (0, 2, 1, 3))], axis=2)

    attn_out = reference_flash_attn_gqa_split_kv(
        q_bhsd, k_full, v_full, causal=True, num_kv_splits=1
    ).astype(np.float64)
    attn_flat = np.transpose(attn_out, (0, 2, 1, 3)).reshape(1, num_heads * head_dim)
    attn_proj = attn_flat @ mapped["layers.0.o_proj.weight"].astype(np.float64).T
    resid1 = x + attn_proj

    # 3. Post-attention RMSNorm
    post_w = mapped["layers.0.post_norm"].astype(np.float64)
    rms2 = 1.0 / np.sqrt(np.mean(resid1 * resid1, axis=-1, keepdims=True) + eps)
    h2 = resid1 * rms2 * post_w

    # 4. Top-K softmax router + MXFP4 routed experts + parallel_add shared expert
    router_logits = h2 @ mapped["layers.0.router"].astype(np.float64).T  # [1, E]
    top_idx = np.argsort(-router_logits[0])[:top_k]
    top_logits = router_logits[0, top_idx]
    top_logits = top_logits - np.max(top_logits)
    top_probs = np.exp(top_logits) / np.sum(np.exp(top_logits))

    moe_acc = np.zeros_like(h2)
    for rank_i, exp_id in enumerate(top_idx):
        w_gate = np.asarray(
            dequantize_mxfp4(
                mapped[f"layers.0.experts.{exp_id}.expert_gate_proj.packed"],
                mapped[f"layers.0.experts.{exp_id}.expert_gate_proj.scale"],
                block_size=32,
                scale_axis=0,
                pack_layout="npair",
                out_dtype="fp64",
            ),
            dtype=np.float64,
        )
        w_up = np.asarray(
            dequantize_mxfp4(
                mapped[f"layers.0.experts.{exp_id}.expert_up_proj.packed"],
                mapped[f"layers.0.experts.{exp_id}.expert_up_proj.scale"],
                block_size=32,
                scale_axis=0,
                pack_layout="npair",
                out_dtype="fp64",
            ),
            dtype=np.float64,
        )
        w_down = np.asarray(
            dequantize_mxfp4(
                mapped[f"layers.0.experts.{exp_id}.expert_down_proj.packed"],
                mapped[f"layers.0.experts.{exp_id}.expert_down_proj.scale"],
                block_size=32,
                scale_axis=0,
                pack_layout="npair",
                out_dtype="fp64",
            ),
            dtype=np.float64,
        )
        gate_out = h2 @ w_gate
        up_out = h2 @ w_up
        down_out = (_silu(gate_out) * up_out) @ w_down
        moe_acc += top_probs[rank_i] * down_out

    sh_gate = h2 @ mapped["layers.0.shared_gate_proj.weight"].astype(np.float64).T
    sh_up = h2 @ mapped["layers.0.shared_up_proj.weight"].astype(np.float64).T
    sh_down = (_silu(sh_gate) * sh_up) @ mapped["layers.0.shared_down_proj.weight"].astype(
        np.float64
    ).T

    return (resid1 + moe_acc + sh_down).astype(np.float32)


def _quantized_matched_ergo_decode_layer_ref(
    hidden_in: NDArray[np.float32],
    k_cache_prefix: NDArray[np.float32],
    v_cache_prefix: NDArray[np.float32],
    mapped: dict[str, NDArray[Any]],
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    top_k: int,
    moe_compute_dtype: Literal["bf16", "fp8"],
    eps: float = 1e-6,
) -> NDArray[np.float32]:
    """Quantization-matched NumPy reference (FP8 RMSNorm + GQA + BF16/FP8 MXFP4 MoE)."""
    h1 = reference_fused_rmsnorm_quant(
        hidden_in, mapped["layers.0.input_norm"].astype(np.float32), eps=eps, mode="fp8_e4m3"
    ).dequantized_fp32
    q = (h1 @ mapped["layers.0.q_proj.weight"].astype(np.float32).T).reshape(1, 1, num_heads, head_dim)
    k_new = (h1 @ mapped["layers.0.k_proj.weight"].astype(np.float32).T).reshape(
        1, 1, num_kv_heads, head_dim
    )
    v_new = (h1 @ mapped["layers.0.v_proj.weight"].astype(np.float32).T).reshape(
        1, 1, num_kv_heads, head_dim
    )
    q_bhsd = np.transpose(q, (0, 2, 1, 3))
    k_full = np.concatenate([k_cache_prefix, np.transpose(k_new, (0, 2, 1, 3))], axis=2)
    v_full = np.concatenate([v_cache_prefix, np.transpose(v_new, (0, 2, 1, 3))], axis=2)

    attn_out = reference_flash_attn_gqa_split_kv(q_bhsd, k_full, v_full, causal=True, num_kv_splits=1)
    attn_flat = np.transpose(attn_out, (0, 2, 1, 3)).reshape(1, num_heads * head_dim)
    resid1 = hidden_in + (attn_flat @ mapped["layers.0.o_proj.weight"].astype(np.float32).T)

    h2 = reference_fused_rmsnorm_quant(
        resid1, mapped["layers.0.post_norm"].astype(np.float32), eps=eps, mode="fp8_e4m3"
    ).dequantized_fp32
    router_logits = h2.astype(np.float64) @ mapped["layers.0.router"].astype(np.float64).T
    top_idx = np.argsort(-router_logits[0])[:top_k]
    top_logits = router_logits[0, top_idx] - np.max(router_logits[0, top_idx])
    top_probs = (np.exp(top_logits) / np.sum(np.exp(top_logits))).astype(np.float32)

    moe_acc = np.zeros_like(h2)
    for rank_i, exp_id in enumerate(top_idx):
        g = reference_mxfp4_moe_gemm(
            h2,
            mapped[f"layers.0.experts.{exp_id}.expert_gate_proj.packed"],
            mapped[f"layers.0.experts.{exp_id}.expert_gate_proj.scale"],
            compute_dtype=moe_compute_dtype,
        )
        u = reference_mxfp4_moe_gemm(
            h2,
            mapped[f"layers.0.experts.{exp_id}.expert_up_proj.packed"],
            mapped[f"layers.0.experts.{exp_id}.expert_up_proj.scale"],
            compute_dtype=moe_compute_dtype,
        )
        sw = (_silu(g.astype(np.float64)) * u.astype(np.float64)).astype(np.float32)
        d = reference_mxfp4_moe_gemm(
            sw,
            mapped[f"layers.0.experts.{exp_id}.expert_down_proj.packed"],
            mapped[f"layers.0.experts.{exp_id}.expert_down_proj.scale"],
            compute_dtype=moe_compute_dtype,
        )
        moe_acc += top_probs[rank_i] * d

    sh_gate = h2 @ mapped["layers.0.shared_gate_proj.weight"].astype(np.float32).T
    sh_up = h2 @ mapped["layers.0.shared_up_proj.weight"].astype(np.float32).T
    sh_hidden = (_silu(sh_gate.astype(np.float64)) * sh_up.astype(np.float64)).astype(np.float32)
    sh_down = sh_hidden @ mapped["layers.0.shared_down_proj.weight"].astype(np.float32).T
    return (resid1 + moe_acc + sh_down).astype(np.float32)


def test_ergo_mxfp4_safetensors_schema_and_archetype_mapping(tmp_path: Path) -> None:
    """Verify genuine `.safetensors` Ergo MXFP4 checkpoint maps with zero unmapped keys."""
    ckpt_path = _write_ergo_layer0_safetensors(tmp_path / "ergo_layer0_mxfp4.safetensors")
    assert ckpt_path.is_file() and ckpt_path.stat().st_size > 0

    spec = match_arch_spec(ERGO_SLICE_HF_CONFIG)
    assert spec is not None
    assert spec.id == "ergo_1_1t_mxfp4"

    meta = infer_model_metadata(ERGO_SLICE_HF_CONFIG, model_id="Amazon-FMR/Ergo-Slice")
    assert meta.archetype == ArchetypeKind.SPARSE_MOE
    assert meta.attention_variant == AttentionVariant.GQA
    assert meta.quant_format == QuantFormat.MXFP4

    graph = SparseMoEArchetype().build_graph(meta, spec)
    assert len(graph.layers) == 1
    assert len(graph.layers[0].ops) == 4

    mapped, key_map, unmapped = load_safetensors_mapped(
        ckpt_path,
        spec,
        num_layers=meta.num_hidden_layers,
        num_experts=meta.num_routed_experts,
    )
    assert unmapped == [], f"Unexpected unmapped Ergo safetensors keys: {unmapped}"
    assert "layers.0.experts.0.expert_gate_proj.packed" in mapped
    assert "layers.0.experts.0.expert_gate_proj.scale" in mapped
    assert mapped["layers.0.experts.0.expert_gate_proj.packed"].dtype == np.uint8
    assert mapped["layers.0.experts.0.expert_gate_proj.scale"].dtype == np.uint8
    assert mapped["layers.0.experts.0.expert_gate_proj.packed"].shape == (128, 64)
    assert mapped["layers.0.experts.0.expert_gate_proj.scale"].shape == (4, 128)
    assert (
        key_map["layers.0.experts.3.expert_down_proj.packed"]
        == "model.layers.0.mlp.experts.3.down_proj.weight_packed"
    )
    assert (
        key_map["layers.0.shared_down_proj.weight"]
        == "model.layers.0.mlp.shared_expert.down_proj.weight"
    )


@pytest.mark.nki_sdk
@pytest.mark.parametrize("moe_compute_dtype", ["bf16", "fp8"])
def test_ergo_mxfp4_decode_layer_vertical_slice_nki_simulate(
    require_nki_sim: None,
    tmp_path: Path,
    moe_compute_dtype: Literal["bf16", "fp8"],
) -> None:
    """End-to-end 1-layer Ergo MXFP4 decode (`rmsnorm -> gqa_attn -> mxfp4_moe`) via `nki.simulate`."""
    del require_nki_sim
    assert is_nki_kernel_instance(get_fused_rmsnorm_quant_nki_kernel(AllocatorMode.COLORING))
    assert is_nki_kernel_instance(get_flash_attn_gqa_nki_kernel(AllocatorMode.COLORING))
    assert is_nki_kernel_instance(get_trn2_mxfp4_nki_kernel(AllocatorMode.COLORING))

    ckpt_path = _write_ergo_layer0_safetensors(tmp_path / f"ergo_layer0_{moe_compute_dtype}.safetensors")
    spec = match_arch_spec(ERGO_SLICE_HF_CONFIG)
    assert spec is not None
    meta = infer_model_metadata(ERGO_SLICE_HF_CONFIG, model_id="Amazon-FMR/Ergo-Slice")
    mapped, _, unmapped = load_safetensors_mapped(
        ckpt_path,
        spec,
        num_layers=meta.num_hidden_layers,
        num_experts=meta.num_routed_experts,
    )
    assert unmapped == []

    rng = np.random.default_rng(4242)
    h = meta.hidden_size
    n_heads = meta.num_attention_heads
    n_kv_heads = meta.num_key_value_heads
    head_dim = meta.head_dim
    top_k = meta.num_experts_per_tok
    prefix_len = 63  # + 1 decode token -> S_kv = 64 (2 tiles of kv_block_size=32)

    hidden_in = rng.normal(0.0, 0.5, size=(1, h)).astype(np.float32)
    k_prefix = rng.normal(0.0, 0.3, size=(1, n_kv_heads, prefix_len, head_dim)).astype(np.float32)
    v_prefix = rng.normal(0.0, 0.3, size=(1, n_kv_heads, prefix_len, head_dim)).astype(np.float32)

    # --- 1. Input RMSNorm + FP8 quant via real nki.simulate ---
    norm1_q, norm1_scale = simulate_fused_rmsnorm_quant(
        hidden_in,
        mapped["layers.0.input_norm"].astype(np.float32),
        eps=1e-6,
    )
    h1_nki = (norm1_q * norm1_scale[:, None]).astype(np.float32)

    # --- 2. GQA projections + KV append + tiled causal FlashAttention via real nki.simulate ---
    q_proj = (h1_nki @ mapped["layers.0.q_proj.weight"].astype(np.float32).T).reshape(
        1, 1, n_heads, head_dim
    )
    k_new = (h1_nki @ mapped["layers.0.k_proj.weight"].astype(np.float32).T).reshape(
        1, 1, n_kv_heads, head_dim
    )
    v_new = (h1_nki @ mapped["layers.0.v_proj.weight"].astype(np.float32).T).reshape(
        1, 1, n_kv_heads, head_dim
    )
    q_bhsd = np.ascontiguousarray(np.transpose(q_proj, (0, 2, 1, 3)))  # [1, 4, 1, 32]
    k_full = np.ascontiguousarray(
        np.concatenate([k_prefix, np.transpose(k_new, (0, 2, 1, 3))], axis=2)
    )  # [1, 2, 64, 32]
    v_full = np.ascontiguousarray(
        np.concatenate([v_prefix, np.transpose(v_new, (0, 2, 1, 3))], axis=2)
    )  # [1, 2, 64, 32]

    attn_nki = simulate_flash_attn_gqa(
        q_bhsd,
        k_full,
        v_full,
        causal=True,
        kv_block_size=32,
        allocator_mode=AllocatorMode.COLORING,
    )
    assert attn_nki.shape == (1, n_heads, 1, head_dim)
    attn_flat = np.transpose(attn_nki, (0, 2, 1, 3)).reshape(1, n_heads * head_dim)
    resid1 = hidden_in + (attn_flat @ mapped["layers.0.o_proj.weight"].astype(np.float32).T)

    # --- 3. Post-attention RMSNorm + FP8 quant via real nki.simulate ---
    norm2_q, norm2_scale = simulate_fused_rmsnorm_quant(
        resid1,
        mapped["layers.0.post_norm"].astype(np.float32),
        eps=1e-6,
    )
    h2_nki = (norm2_q * norm2_scale[:, None]).astype(np.float32)

    # --- 4. Top-K softmax router + Routed MXFP4 experts via real nki.simulate + Shared expert ---
    router_logits = h2_nki.astype(np.float64) @ mapped["layers.0.router"].astype(np.float64).T
    top_idx = np.argsort(-router_logits[0])[:top_k]
    top_logits = router_logits[0, top_idx] - np.max(router_logits[0, top_idx])
    top_probs = (np.exp(top_logits) / np.sum(np.exp(top_logits))).astype(np.float32)

    moe_acc = np.zeros_like(h2_nki)
    for rank_i, exp_id in enumerate(top_idx):
        gate_nki = simulate_trn2_mxfp4_gemm(
            h2_nki,
            mapped[f"layers.0.experts.{exp_id}.expert_gate_proj.packed"],
            mapped[f"layers.0.experts.{exp_id}.expert_gate_proj.scale"],
            compute_dtype=moe_compute_dtype,
            dequant_mode=DequantMode.LUT256_GATHER,
            allocator_mode=AllocatorMode.COLORING,
        )
        up_nki = simulate_trn2_mxfp4_gemm(
            h2_nki,
            mapped[f"layers.0.experts.{exp_id}.expert_up_proj.packed"],
            mapped[f"layers.0.experts.{exp_id}.expert_up_proj.scale"],
            compute_dtype=moe_compute_dtype,
            dequant_mode=DequantMode.LUT256_GATHER,
            allocator_mode=AllocatorMode.COLORING,
        )
        swiglu_act = (_silu(gate_nki.astype(np.float64)) * up_nki.astype(np.float64)).astype(
            np.float32
        )
        down_nki = simulate_trn2_mxfp4_gemm(
            swiglu_act,
            mapped[f"layers.0.experts.{exp_id}.expert_down_proj.packed"],
            mapped[f"layers.0.experts.{exp_id}.expert_down_proj.scale"],
            compute_dtype=moe_compute_dtype,
            dequant_mode=DequantMode.LUT256_GATHER,
            allocator_mode=AllocatorMode.COLORING,
        )
        moe_acc += top_probs[rank_i] * down_nki

    sh_gate = h2_nki @ mapped["layers.0.shared_gate_proj.weight"].astype(np.float32).T
    sh_up = h2_nki @ mapped["layers.0.shared_up_proj.weight"].astype(np.float32).T
    sh_hidden = (_silu(sh_gate.astype(np.float64)) * sh_up.astype(np.float64)).astype(np.float32)
    sh_down = sh_hidden @ mapped["layers.0.shared_down_proj.weight"].astype(np.float32).T

    nki_layer_out = (resid1 + moe_acc + sh_down).astype(np.float32)

    # --- 5. Golden reference verification (quantized-matched parity + FP64 layer fidelity) ---
    quant_ref_out = _quantized_matched_ergo_decode_layer_ref(
        hidden_in,
        k_prefix,
        v_prefix,
        mapped,
        num_heads=n_heads,
        num_kv_heads=n_kv_heads,
        head_dim=head_dim,
        top_k=top_k,
        moe_compute_dtype=moe_compute_dtype,
    )
    golden_fp64_out = _golden_ergo_decode_layer_fp64(
        hidden_in,
        k_prefix,
        v_prefix,
        mapped,
        num_heads=n_heads,
        num_kv_heads=n_kv_heads,
        head_dim=head_dim,
        top_k=top_k,
    )
    assert nki_layer_out.shape == golden_fp64_out.shape == (1, h)
    assert np.all(np.isfinite(nki_layer_out))

    # (a) Exact NKI kernel parity vs quantized-matched NumPy reference
    q_diff = np.abs(nki_layer_out - quant_ref_out)
    q_max_abs = float(np.max(q_diff))
    q_rel_l2 = float(
        np.linalg.norm(nki_layer_out - quant_ref_out)
        / max(float(np.linalg.norm(quant_ref_out)), 1e-8)
    )

    # (b) End-to-end layer fidelity vs unquantized FP64 golden reference (and pure quant floor)
    abs_diff = np.abs(nki_layer_out - golden_fp64_out)
    max_abs_err = float(np.max(abs_diff))
    rel_l2_err = float(
        np.linalg.norm(nki_layer_out - golden_fp64_out)
        / max(float(np.linalg.norm(golden_fp64_out)), 1e-8)
    )
    max_rel_err = float(np.max(abs_diff / np.maximum(np.abs(golden_fp64_out), 0.5)))
    ref_rel_l2 = float(
        np.linalg.norm(quant_ref_out - golden_fp64_out)
        / max(float(np.linalg.norm(golden_fp64_out)), 1e-8)
    )

    print(
        f"[ergo_vertical_slice:{moe_compute_dtype}] "
        f"vs_quant_ref(max_abs={q_max_abs:.6f}, rel_l2={q_rel_l2:.6f}) "
        f"vs_fp64_golden(max_abs={max_abs_err:.6f}, max_rel={max_rel_err:.6f}, "
        f"rel_l2={rel_l2_err:.6f}, quant_floor_rel_l2={ref_rel_l2:.6f})"
    )
    # NKI simulation must match the quantized-matched reference within 0.005 abs / 0.2% rel L2
    assert q_max_abs < 0.005
    assert q_rel_l2 < 0.002
    # And track the mathematical FP8-RMSNorm + MXFP4 quantization floor within 0.2% rel L2
    assert abs(rel_l2_err - ref_rel_l2) < 0.002
    assert max_abs_err < (0.15 if moe_compute_dtype == "fp8" else 0.12)
    assert max_rel_err < (0.22 if moe_compute_dtype == "fp8" else 0.16)
    assert rel_l2_err < (0.06 if moe_compute_dtype == "fp8" else 0.05)
