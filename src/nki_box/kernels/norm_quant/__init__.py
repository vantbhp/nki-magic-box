# SPDX-License-Identifier: Apache-2.0
"""Primitive #4: Fused RMSNorm + Dynamic FP8 / MXFP8 Quantization inside SBUF."""

from nki_box.kernels.norm_quant.fused_rmsnorm_quant import (
    MXFP8_EMAX,
    TRN2_FP8_E4M3_MAX,
    FusedRmsNormQuantOutput,
    dispatch_rmsnorm_quant_nkilib,
    fused_rmsnorm_quant_nki,
    get_fused_rmsnorm_quant_nki_kernel,
    reference_fused_rmsnorm_quant,
    simulate_fused_rmsnorm_quant,
    validate_rmsnorm_quant_shapes,
)

__all__ = [
    "MXFP8_EMAX",
    "TRN2_FP8_E4M3_MAX",
    "FusedRmsNormQuantOutput",
    "dispatch_rmsnorm_quant_nkilib",
    "fused_rmsnorm_quant_nki",
    "get_fused_rmsnorm_quant_nki_kernel",
    "reference_fused_rmsnorm_quant",
    "simulate_fused_rmsnorm_quant",
    "validate_rmsnorm_quant_shapes",
]
