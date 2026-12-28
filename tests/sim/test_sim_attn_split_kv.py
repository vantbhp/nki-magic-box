# SPDX-License-Identifier: Apache-2.0
"""Golden oracle parity & NKI SDK simulation tests for Primitive #2 (FlashAttn GQA Split-KV + MLA)."""

from __future__ import annotations

import numpy as np
import pytest

from nki_box.contracts.kernel import AllocatorMode
from nki_box.kernels.attn import (
    dequantize_fp8_e4m3fn,
    get_flash_attn_gqa_nki_kernel,
    quantize_fp8_e4m3fn,
    reference_flash_attn_gqa_split_kv,
    reference_mla_absorbed_attention,
    reference_mla_unabsorbed_attention,
    simulate_flash_attn_gqa,
    simulate_flash_attn_single_head,
)
from nki_box.kernels.dispatch import is_nki_kernel_instance


def test_gqa_split_kv_matches_unsplit_global_and_sliding_window() -> None:
    """Verify Split-KV online LSE reduction (splits=1,2,4,8) is exact for global & sliding window."""
    rng = np.random.default_rng(11)
    q = rng.normal(0.0, 0.5, size=(2, 8, 16, 64)).astype(np.float32)
    k = rng.normal(0.0, 0.5, size=(2, 2, 64, 64)).astype(np.float32)
    v = rng.normal(0.0, 0.5, size=(2, 2, 64, 64)).astype(np.float32)

    ref_global = reference_flash_attn_gqa_split_kv(q, k, v, causal=True, num_kv_splits=1)
    for splits in (2, 4, 8):
        out_split = reference_flash_attn_gqa_split_kv(q, k, v, causal=True, num_kv_splits=splits)
        np.testing.assert_allclose(out_split, ref_global, rtol=1e-5, atol=1e-5)

    # Sliding Window Attention (W=16) must differ from global and stay exact across KV splits
    ref_sw = reference_flash_attn_gqa_split_kv(
        q, k, v, causal=True, sliding_window=16, num_kv_splits=1
    )
    out_sw_split = reference_flash_attn_gqa_split_kv(
        q, k, v, causal=True, sliding_window=16, num_kv_splits=4
    )
    np.testing.assert_allclose(out_sw_split, ref_sw, rtol=1e-5, atol=1e-5)
    assert not np.allclose(ref_sw, ref_global)


def test_fp8_e4m3fn_split_kv_accuracy_and_codec() -> None:
    """Verify OCP FP8 E4M3FN KV cache codec and Split-KV parity."""
    rng = np.random.default_rng(29)
    x = rng.normal(0.0, 1.5, size=(2, 2, 64, 64)).astype(np.float32)
    fp8 = quantize_fp8_e4m3fn(x, scale_axis=(2, 3))
    x_rec = dequantize_fp8_e4m3fn(fp8)
    rel_err = float(np.linalg.norm(x_rec - x) / np.linalg.norm(x))
    assert rel_err < 0.05

    q = rng.normal(0.0, 0.4, size=(2, 8, 8, 64)).astype(np.float32)
    k = rng.normal(0.0, 0.4, size=(2, 2, 64, 64)).astype(np.float32)
    v = rng.normal(0.0, 0.4, size=(2, 2, 64, 64)).astype(np.float32)

    out_bf16 = reference_flash_attn_gqa_split_kv(q, k, v, kv_cache_dtype="bf16", num_kv_splits=4)
    out_fp8_1 = reference_flash_attn_gqa_split_kv(q, k, v, kv_cache_dtype="fp8_e4m3", num_kv_splits=1)
    out_fp8_4 = reference_flash_attn_gqa_split_kv(q, k, v, kv_cache_dtype="fp8_e4m3", num_kv_splits=4)
    np.testing.assert_allclose(out_fp8_4, out_fp8_1, rtol=1e-5, atol=1e-5)
    attn_rel_err = float(np.linalg.norm(out_fp8_4 - out_bf16) / np.linalg.norm(out_bf16))
    assert attn_rel_err < 0.06


def test_mla_low_rank_absorbed_matches_unabsorbed_decompressed() -> None:
    """Prove MLA weight absorption matches full decompressed KV attention to FP32 precision."""
    rng = np.random.default_rng(53)
    bsz, heads, s_q, s_kv, d_nope, d_rope, d_latent, d_v = 2, 4, 8, 32, 32, 16, 24, 32
    q_nope = rng.normal(0.0, 0.3, size=(bsz, heads, s_q, d_nope)).astype(np.float32)
    q_rope = rng.normal(0.0, 0.3, size=(bsz, heads, s_q, d_rope)).astype(np.float32)
    c_kv = rng.normal(0.0, 0.3, size=(bsz, s_kv, d_latent)).astype(np.float32)
    k_pe = rng.normal(0.0, 0.3, size=(bsz, s_kv, d_rope)).astype(np.float32)
    w_uk = rng.normal(0.0, 0.3, size=(heads, d_nope, d_latent)).astype(np.float32)
    w_uv = rng.normal(0.0, 0.3, size=(heads, d_v, d_latent)).astype(np.float32)

    out_absorbed = reference_mla_absorbed_attention(
        q_nope, q_rope, c_kv, k_pe, w_uk, w_uv, causal=True
    )
    out_unabsorbed = reference_mla_unabsorbed_attention(
        q_nope, q_rope, c_kv, k_pe, w_uk, w_uv, causal=True
    )
    np.testing.assert_allclose(out_absorbed, out_unabsorbed, rtol=1e-5, atol=1e-5)


@pytest.mark.nki_sdk
def test_nki_simulate_flash_attn_single_head(require_nki_sim: None) -> None:
    """Real `nki.simulate` test for tiled FlashAttention single-head slice (non-causal)."""
    del require_nki_sim
    assert is_nki_kernel_instance(get_flash_attn_gqa_nki_kernel(AllocatorMode.COLORING))

    rng = np.random.default_rng(88)
    q = rng.normal(0.0, 0.3, size=(64, 64)).astype(np.float32)
    k = rng.normal(0.0, 0.3, size=(128, 64)).astype(np.float32)
    v = rng.normal(0.0, 0.3, size=(128, 64)).astype(np.float32)

    sim_out = simulate_flash_attn_single_head(q, k, v, causal=False, kv_block_size=64)
    ref_out = reference_flash_attn_gqa_split_kv(
        q[None, None, :, :], k[None, None, :, :], v[None, None, :, :], causal=False
    )[0, 0]
    np.testing.assert_allclose(sim_out, ref_out, rtol=2e-2, atol=2e-2)


@pytest.mark.nki_sdk
@pytest.mark.parametrize(
    ("s_q", "s_kv", "kv_block_size", "causal"),
    [
        (64, 128, 32, True),
        (1, 128, 32, True),
        (32, 128, 64, False),
    ],
)
def test_nki_simulate_flash_attn_multihead_gqa_causal_tiled(
    require_nki_sim: None,
    s_q: int,
    s_kv: int,
    kv_block_size: int,
    causal: bool,
) -> None:
    """Real `nki.simulate` parity for tiled multi-head GQA (`H_q=8, H_kv=2`) with causal mask."""
    del require_nki_sim
    assert is_nki_kernel_instance(get_flash_attn_gqa_nki_kernel(AllocatorMode.LINEAR))

    rng = np.random.default_rng(100 + s_q + kv_block_size + int(causal))
    q = rng.normal(0.0, 0.35, size=(1, 8, s_q, 64)).astype(np.float32)
    k = rng.normal(0.0, 0.35, size=(1, 2, s_kv, 64)).astype(np.float32)
    v = rng.normal(0.0, 0.35, size=(1, 2, s_kv, 64)).astype(np.float32)

    sim_out = simulate_flash_attn_gqa(
        q,
        k,
        v,
        causal=causal,
        kv_block_size=kv_block_size,
        allocator_mode=AllocatorMode.LINEAR,
    )
    ref_out = reference_flash_attn_gqa_split_kv(q, k, v, causal=causal, num_kv_splits=1)
    assert sim_out.shape == ref_out.shape
    np.testing.assert_allclose(sim_out, ref_out, rtol=2e-2, atol=2e-2)
