# SPDX-License-Identifier: Apache-2.0
"""Primitive #2: FlashAttention GQA Split-KV, Sliding Window, FP8 KV, and MLA Absorption."""

from nki_box.kernels.attn.flash_attn_gqa_split_kv import (
    FP8_E4M3FN_LUT,
    FP8_E4M3FN_MAX,
    Fp8Tensor,
    dequantize_fp8_e4m3fn,
    flash_attn_gqa_split_kv_nki,
    get_flash_attn_gqa_nki_kernel,
    quantize_fp8_e4m3fn,
    reference_flash_attn_gqa_split_kv,
    reference_mla_absorbed_attention,
    reference_mla_unabsorbed_attention,
    simulate_flash_attn_gqa,
    simulate_flash_attn_single_head,
    validate_flash_attn_gqa_shapes,
)

__all__ = [
    "FP8_E4M3FN_LUT",
    "FP8_E4M3FN_MAX",
    "Fp8Tensor",
    "dequantize_fp8_e4m3fn",
    "flash_attn_gqa_split_kv_nki",
    "get_flash_attn_gqa_nki_kernel",
    "quantize_fp8_e4m3fn",
    "reference_flash_attn_gqa_split_kv",
    "reference_mla_absorbed_attention",
    "reference_mla_unabsorbed_attention",
    "simulate_flash_attn_gqa",
    "simulate_flash_attn_single_head",
    "validate_flash_attn_gqa_shapes",
]
