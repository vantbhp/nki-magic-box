# SPDX-License-Identifier: Apache-2.0
"""Trainium3 (NeuronCore-v4) hardware `nisa.nc_matmul_mx` MXFP4 kernel & parity oracle."""

from __future__ import annotations

import importlib
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from nki_box.contracts.hardware import CapabilityMatrix
from nki_box.contracts.kernel import DequantMode
from nki_box.kernels.dispatch import is_nki_sdk_available
from nki_box.kernels.mxfp4.format_ocp import OCP_MXFP4_BLOCK_SIZE, build_lut256_tables
from nki_box.kernels.mxfp4.trn2_fused_moe_gemm import reference_mxfp4_moe_gemm


def supports_trn3_hw_mx(capabilities: CapabilityMatrix) -> bool:
    """Return True iff target silicon supports hardware `nisa.nc_matmul_mx`."""
    return capabilities.supports_hw_nc_matmul_mx


def reference_trn3_mx_matmul(
    x: NDArray[np.floating[Any]],
    w_packed: NDArray[np.uint8],
    w_scales: NDArray[np.uint8],
    *,
    block_size: int = OCP_MXFP4_BLOCK_SIZE,
    pack_layout: Literal["npair", "adjacent"] = "npair",
    compute_dtype: Literal["fp8", "bf16", "fp32"] = "bf16",
) -> NDArray[np.float32]:
    """Golden reference guaranteeing bit-exact MXFP4 parity between trn3 HW MX and trn2 LUT256."""
    return reference_mxfp4_moe_gemm(
        x,
        w_packed,
        w_scales,
        block_size=block_size,
        pack_layout=pack_layout,
        compute_dtype=compute_dtype,
        dequant_mode=DequantMode.LUT256_GATHER,
        lut_tables=build_lut256_tables(),
    )


def _define_trn3_mx_matmul_kernel() -> Any:
    """Construct Trainium3 hardware MX matmul NKI kernel using `nisa.nc_matmul_mx`."""
    if not is_nki_sdk_available():
        return None

    nki = importlib.import_module("nki")
    nisa = importlib.import_module("nki.isa")
    nl = importlib.import_module("nki.language")

    def _trn3_mxfp4_hw_matmul_kernel(
        x_mx_hbm: Any,
        x_scale_hbm: Any,
        w_mx_hbm: Any,
        w_scale_hbm: Any,
    ) -> Any:
        """NeuronCore-v4 native MX matmul invoking `nisa.nc_matmul_mx` (`nl.float4_e2m1fn_x4`)."""
        m_dim, k_packed = x_mx_hbm.shape
        _, n_dim = w_mx_hbm.shape
        p_max = nl.tile_size.pmax
        k_tile_packed = p_max  # Each x4 lane packs 4 E2M1 elements -> 512 K-elements per 128 tile
        n_tile = min(n_dim, 512)
        num_m = (m_dim + p_max - 1) // p_max
        num_n = (n_dim + n_tile - 1) // n_tile
        num_k = (k_packed + k_tile_packed - 1) // k_tile_packed

        out_hbm = nl.ndarray((m_dim, n_dim), dtype=nl.float32, buffer=nl.shared_hbm)
        fp4_x4_dtype = getattr(nl, "float4_e2m1fn_x4", nl.uint16)

        for m_idx in nl.affine_range(num_m):
            m_off = m_idx * p_max
            for n_idx in nl.affine_range(num_n):
                n_off = n_idx * n_tile
                acc_psum = nl.zeros((p_max, n_tile), dtype=nl.float32, buffer=nl.psum)

                for k_idx in nl.sequential_range(num_k):
                    k_off = k_idx * k_tile_packed
                    s_off = k_idx * (k_tile_packed // 8)
                    x_sb = nl.ndarray((k_tile_packed, p_max), dtype=fp4_x4_dtype, buffer=nl.sbuf)
                    w_sb = nl.ndarray((k_tile_packed, n_tile), dtype=fp4_x4_dtype, buffer=nl.sbuf)
                    xs_sb = nl.ndarray((k_tile_packed // 8, p_max), dtype=nl.uint8, buffer=nl.sbuf)
                    ws_sb = nl.ndarray((k_tile_packed // 8, n_tile), dtype=nl.uint8, buffer=nl.sbuf)

                    nisa.dma_copy(
                        dst=x_sb,
                        src=x_mx_hbm[m_off : m_off + p_max, k_off : k_off + k_tile_packed].T,
                        oob_mode=nisa.oob_mode.skip,
                    )
                    nisa.dma_copy(
                        dst=w_sb,
                        src=w_mx_hbm[k_off : k_off + k_tile_packed, n_off : n_off + n_tile],
                        oob_mode=nisa.oob_mode.skip,
                    )
                    nisa.dma_copy(
                        dst=xs_sb,
                        src=x_scale_hbm[m_off : m_off + p_max, s_off : s_off + k_tile_packed // 8].T,
                        oob_mode=nisa.oob_mode.skip,
                    )
                    nisa.dma_copy(
                        dst=ws_sb,
                        src=w_scale_hbm[s_off : s_off + k_tile_packed // 8, n_off : n_off + n_tile],
                        oob_mode=nisa.oob_mode.skip,
                    )

                    nisa.nc_matmul_mx(
                        dst=acc_psum,
                        stationary=x_sb,
                        moving=w_sb,
                        stationary_scale=xs_sb,
                        moving_scale=ws_sb,
                    )

                out_sb = nl.ndarray((p_max, n_tile), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=out_sb, src=acc_psum)
                nisa.dma_copy(
                    dst=out_hbm[m_off : m_off + p_max, n_off : n_off + n_tile],
                    src=out_sb,
                    oob_mode=nisa.oob_mode.skip,
                )

        return out_hbm

    return nki.jit(_trn3_mxfp4_hw_matmul_kernel)


trn3_mxfp4_hw_matmul_nki: Any = _define_trn3_mx_matmul_kernel()
