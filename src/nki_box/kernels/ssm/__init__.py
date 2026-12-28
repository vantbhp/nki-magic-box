# SPDX-License-Identifier: Apache-2.0
"""Primitive #3: Gated DeltaNet & Mamba-2 chunkwise prefill and SBUF-pinned recurrent decode."""

from nki_box.kernels.ssm.linear_ssm_decode import (
    SbufPinningCapacity,
    get_linear_ssm_decode_nki_kernel,
    linear_ssm_decode_nki,
    reference_gated_deltanet_chunkwise,
    reference_gated_deltanet_recurrent,
    reference_mamba2_ssd_step,
    sbuf_pinning_capacity,
    simulate_linear_ssm_decode_step,
)

__all__ = [
    "SbufPinningCapacity",
    "get_linear_ssm_decode_nki_kernel",
    "linear_ssm_decode_nki",
    "reference_gated_deltanet_chunkwise",
    "reference_gated_deltanet_recurrent",
    "reference_mamba2_ssd_step",
    "sbuf_pinning_capacity",
    "simulate_linear_ssm_decode_step",
]
