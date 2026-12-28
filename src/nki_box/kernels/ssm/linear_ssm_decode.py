# SPDX-License-Identifier: Apache-2.0
"""Primitive #3: Gated DeltaNet / Mamba-2 chunkwise C=128 prefill & SBUF-pinned recurrent decode."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from nki_box.kernels.dispatch import is_nki_sdk_available

DTYPE_BYTES: dict[str, int] = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
    "fp8": 1,
    "fp8_e4m3": 1,
}


@dataclass(frozen=True, slots=True)
class SbufPinningCapacity:
    """Exact SBUF recurrent-state pinning capacity per Physical NeuronCore (PNC)."""

    head_dim: int
    dtype: str
    dtype_bytes: int
    state_bytes_per_bh: int
    sbuf_total_mib: float
    scratch_reserve_mib: float
    pinned_budget_mib: float
    max_bh_per_pnc: int


def sbuf_pinning_capacity(
    head_dim: int,
    dtype: Literal["fp32", "bf16", "fp16", "fp8", "fp8_e4m3"] = "bf16",
    *,
    sbuf_mib_per_pnc: float = 28.0,
    scratch_reserve_mib: float = 8.0,
) -> SbufPinningCapacity:
    """Compute exact `(B*H)` recurrent states pinnable in SBUF per Physical NeuronCore.

    Out of 28 MiB SBUF per NeuronCore-v3 (with 8 MiB reserved for activations, projections,
    and double-buffered scratch -> 20 MiB = 20,480 KiB pinned state budget):
      - `head_dim=128, fp32` (`64 KiB/state`) -> `320` `(B*H)` per PNC
      - `head_dim=128, bf16` (`32 KiB/state`) -> `640` `(B*H)` per PNC
      - `head_dim=64,  fp32` / `head_dim=128, fp8` (`16 KiB/state`) -> `1280` `(B*H)` per PNC
      - `head_dim=64,  bf16` (`8 KiB/state`) -> `2560` `(B*H)` per PNC
    """
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"Unsupported dtype '{dtype}'. Supported: {sorted(DTYPE_BYTES)}")
    if scratch_reserve_mib < 0.0 or scratch_reserve_mib >= sbuf_mib_per_pnc:
        raise ValueError(
            f"scratch_reserve_mib ({scratch_reserve_mib}) must lie in [0, {sbuf_mib_per_pnc})."
        )

    dtype_bytes = DTYPE_BYTES[dtype]
    state_bytes = head_dim * head_dim * dtype_bytes
    pinned_budget_mib = sbuf_mib_per_pnc - scratch_reserve_mib
    pinned_budget_bytes = int(pinned_budget_mib * 1024.0 * 1024.0)
    max_bh = pinned_budget_bytes // state_bytes
    return SbufPinningCapacity(
        head_dim=head_dim,
        dtype=dtype,
        dtype_bytes=dtype_bytes,
        state_bytes_per_bh=state_bytes,
        sbuf_total_mib=sbuf_mib_per_pnc,
        scratch_reserve_mib=scratch_reserve_mib,
        pinned_budget_mib=pinned_budget_mib,
        max_bh_per_pnc=max_bh,
    )


def reference_gated_deltanet_recurrent(
    q: NDArray[np.floating[Any]],
    k: NDArray[np.floating[Any]],
    v: NDArray[np.floating[Any]],
    alpha: NDArray[np.floating[Any]],
    beta: NDArray[np.floating[Any]],
    *,
    initial_state: NDArray[np.floating[Any]] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Exact recurrent decode oracle for Gated DeltaNet.

    Recurrence per token `t`:
        `S_t = alpha_t * S_{t-1} + beta_t * k_t (v_t - (alpha_t S_{t-1})^T k_t)^T`
        `o_t = S_t^T q_t`

    Shapes:
        q, k: `[B, H, T, D_k]`
        v: `[B, H, T, D_v]`
        alpha, beta: `[B, H, T]`
        initial_state: optional `[B, H, D_k, D_v]`
    """
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    a64 = np.asarray(alpha, dtype=np.float64)
    b64 = np.asarray(beta, dtype=np.float64)

    bsz, heads, seq_len, d_k = q64.shape
    d_v = v64.shape[-1]
    if k64.shape != (bsz, heads, seq_len, d_k):
        raise ValueError(f"k shape {k64.shape} must match q shape {q64.shape}")
    if v64.shape[:3] != (bsz, heads, seq_len):
        raise ValueError(f"v leading dims {v64.shape[:3]} must match {(bsz, heads, seq_len)}")
    if a64.shape != (bsz, heads, seq_len) or b64.shape != (bsz, heads, seq_len):
        raise ValueError("alpha and beta must have shape [B, H, T].")

    state = (
        np.zeros((bsz, heads, d_k, d_v), dtype=np.float64)
        if initial_state is None
        else np.asarray(initial_state, dtype=np.float64).copy()
    )
    outputs = np.empty((bsz, heads, seq_len, d_v), dtype=np.float64)

    for t in range(seq_len):
        alpha_t = a64[:, :, t, None, None]  # [B, H, 1, 1]
        beta_t = b64[:, :, t, None]  # [B, H, 1]
        k_t = k64[:, :, t, :]  # [B, H, D_k]
        v_t = v64[:, :, t, :]  # [B, H, D_v]
        q_t = q64[:, :, t, :]  # [B, H, D_k]

        decayed = alpha_t * state  # [B, H, D_k, D_v]
        # (alpha_t S_{t-1})^T k_t -> [B, H, D_v]
        pred_v = np.einsum("bhkv,bhk->bhv", decayed, k_t)
        delta_v = beta_t * (v_t - pred_v)
        # S_t = alpha_t S_{t-1} + k_t delta_v^T
        state = decayed + np.einsum("bhk,bhv->bhkv", k_t, delta_v)
        # o_t = S_t^T q_t -> [B, H, D_v]
        outputs[:, :, t, :] = np.einsum("bhkv,bhk->bhv", state, q_t)

    return outputs.astype(np.float32), state.astype(np.float32)


def reference_gated_deltanet_chunkwise(
    q: NDArray[np.floating[Any]],
    k: NDArray[np.floating[Any]],
    v: NDArray[np.floating[Any]],
    alpha: NDArray[np.floating[Any]],
    beta: NDArray[np.floating[Any]],
    *,
    initial_state: NDArray[np.floating[Any]] | None = None,
    chunk_size: int = 128,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Exact WY-representation chunkwise (`C=128`) prefill for Gated DeltaNet.

    Mathematically identical to `reference_gated_deltanet_recurrent` using `C x C` lower-triangular
    WY solves and systolic-friendly `C x D` matrix multiplications (`C=128` matches Trainium2 TensorE).
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    a64 = np.asarray(alpha, dtype=np.float64)
    b64 = np.asarray(beta, dtype=np.float64)

    bsz, heads, seq_len, d_k = q64.shape
    d_v = v64.shape[-1]
    if np.any(a64 <= 0.0):
        raise ValueError("Gated DeltaNet decay `alpha` must be strictly positive (> 0).")

    state = (
        np.zeros((bsz, heads, d_k, d_v), dtype=np.float64)
        if initial_state is None
        else np.asarray(initial_state, dtype=np.float64).copy()
    )
    outputs = np.empty((bsz, heads, seq_len, d_v), dtype=np.float64)

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        c_len = end - start

        q_c = q64[:, :, start:end, :]  # [B, H, C, D_k]
        k_c = k64[:, :, start:end, :]  # [B, H, C, D_k]
        v_c = v64[:, :, start:end, :]  # [B, H, C, D_v]
        a_c = a64[:, :, start:end]  # [B, H, C]
        b_c = b64[:, :, start:end]  # [B, H, C]

        # Cumulative log-decay g_t = sum_{j=0..t} log(alpha_j), gamma_{t, s} = exp(g_t - g_s) for t >= s
        log_a = np.log(a_c)
        g = np.cumsum(log_a, axis=-1)  # [B, H, C]
        gamma_init = np.exp(g)  # [B, H, C], decay from chunk start to t

        diff = g[:, :, :, None] - g[:, :, None, :]  # [B, H, C, C]
        tril_mask = np.tril(np.ones((c_len, c_len), dtype=bool))
        strict_tril = np.tril(np.ones((c_len, c_len), dtype=bool), k=-1)
        gamma_mat = np.where(tril_mask[None, None, :, :], np.exp(np.minimum(diff, 0.0)), 0.0)

        # Build unit lower-triangular WY system: L[t, s] = beta_t * gamma_{t,s} * (k_t^T k_s) for s < t
        kk = np.einsum("bhtd,bhsd->bhts", k_c, k_c)
        eye = np.eye(c_len, dtype=np.float64)[None, None, :, :]
        l_mat = eye + np.where(
            strict_tril[None, None, :, :],
            b_c[:, :, :, None] * gamma_mat * kk,
            0.0,
        )

        # Solve L @ D = diag(beta) V - diag(beta * gamma_init) (K @ S_init)
        k_state = np.einsum("bhtd,bhdv->bhtv", k_c, state)
        rhs = b_c[:, :, :, None] * (v_c - gamma_init[:, :, :, None] * k_state)
        d_mat = np.linalg.solve(l_mat, rhs)  # [B, H, C, D_v]

        # Outputs: O = diag(gamma_init) (Q @ S_init) + (gamma_mat * (Q @ K^T)) @ D
        qk = np.einsum("bhtd,bhsd->bhts", q_c, k_c)
        attn_c = np.where(tril_mask[None, None, :, :], gamma_mat * qk, 0.0)
        o_from_state = gamma_init[:, :, :, None] * np.einsum("bhtd,bhdv->bhtv", q_c, state)
        o_intra = np.einsum("bhts,bhsv->bhtv", attn_c, d_mat)
        outputs[:, :, start:end, :] = o_from_state + o_intra

        # End-of-chunk state update: S_end = gamma_{C-1} S_init + (diag(gamma_{C-1,:}) K)^T @ D
        gamma_end = gamma_init[:, :, -1, None, None]  # [B, H, 1, 1]
        gamma_to_end = gamma_mat[:, :, -1, :]  # [B, H, C]
        k_decayed = k_c * gamma_to_end[:, :, :, None]
        state = gamma_end * state + np.einsum("bhtd,bhtv->bhdv", k_decayed, d_mat)

    return outputs.astype(np.float32), state.astype(np.float32)


def reference_mamba2_ssd_step(
    x: NDArray[np.floating[Any]],
    dt: NDArray[np.floating[Any]],
    a_scalar: NDArray[np.floating[Any]],
    b_vec: NDArray[np.floating[Any]],
    c_vec: NDArray[np.floating[Any]],
    *,
    state: NDArray[np.floating[Any]] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Single-step Mamba-2 State Space Duality (SSD) recurrent decode oracle.

    `S_t = exp(dt * A) * S_{t-1} + dt * (B_t outer x_t)`, `y_t = S_t^T C_t`.
    Shapes: `x: [B, H, P]`, `dt: [B, H]`, `a_scalar: [H]` (negative), `b_vec, c_vec: [B, H, N]`.
    """
    x64 = np.asarray(x, dtype=np.float64)
    dt64 = np.asarray(dt, dtype=np.float64)
    a64 = np.asarray(a_scalar, dtype=np.float64)
    b64 = np.asarray(b_vec, dtype=np.float64)
    c64 = np.asarray(c_vec, dtype=np.float64)

    bsz, heads, head_dim = x64.shape
    state_dim = b64.shape[-1]
    prev_s = (
        np.zeros((bsz, heads, state_dim, head_dim), dtype=np.float64)
        if state is None
        else np.asarray(state, dtype=np.float64)
    )
    decay = np.exp(dt64 * a64[None, :])[:, :, None, None]
    next_s = decay * prev_s + dt64[:, :, None, None] * np.einsum("bhn,bhp->bhnp", b64, x64)
    y = np.einsum("bhnp,bhn->bhp", next_s, c64)
    return y.astype(np.float32), next_s.astype(np.float32)


def _define_linear_ssm_decode_nki_kernel() -> Any:
    """Construct the real `@nki.jit` SBUF-pinned Gated DeltaNet decode kernel with `nisa.dma_transpose`."""
    if not is_nki_sdk_available():
        return None

    nki = importlib.import_module("nki")
    nisa = importlib.import_module("nki.isa")
    nl = importlib.import_module("nki.language")

    def _linear_ssm_decode_kernel(
        state_hbm: Any,
        q_hbm: Any,
        k_hbm: Any,
        v_hbm: Any,
        alpha_hbm: Any,
        beta_hbm: Any,
    ) -> tuple[Any, Any]:
        """Single-step Gated DeltaNet decode kernel using `nisa.dma_transpose` (`dge_mode.hwdge`).

        Per official AWS Neuron ISA rules for `nisa.dma_transpose` under `dge_mode=hwdge`:
          - 2-byte dtype (BF16/FP16)
          - Partition block shapes in `{2, 4, 8, 16}`
          - Output buffer allocated with `nl.empty_like(..., transpose_axes=...)`
        """
        d_k, d_v = state_hbm.shape  # Typically (128, 128) in BF16 (2-byte dtype)
        out_hbm = nl.ndarray((1, d_v), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        next_state_hbm = nl.ndarray((d_k, d_v), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        # Load state transposed via hardware DGE (`dge_mode.hwdge`) in 2-byte BF16
        state_t_sb = nl.empty_like(state_hbm, dtype=nl.bfloat16, buffer=nl.sbuf, transpose_axes=(1, 0))
        nisa.dma_transpose(
            dst=state_t_sb,
            src=state_hbm,
            dge_mode=nisa.dge_mode.hwdge,
        )

        q_sb = nl.ndarray((d_k, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        k_sb = nl.ndarray((d_k, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        v_sb = nl.ndarray((d_v, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        alpha_sb = nl.ndarray((d_k, 1), dtype=nl.float32, buffer=nl.sbuf)
        beta_sb = nl.ndarray((d_v, 1), dtype=nl.float32, buffer=nl.sbuf)

        nisa.dma_copy(dst=q_sb, src=q_hbm, oob_mode=nisa.oob_mode.skip)
        nisa.dma_copy(dst=k_sb, src=k_hbm, oob_mode=nisa.oob_mode.skip)
        nisa.dma_copy(dst=v_sb, src=v_hbm, oob_mode=nisa.oob_mode.skip)
        nisa.dma_copy(dst=alpha_sb, src=alpha_hbm, oob_mode=nisa.oob_mode.skip)
        nisa.dma_copy(dst=beta_sb, src=beta_hbm, oob_mode=nisa.oob_mode.skip)

        decayed_t = nl.ndarray((d_v, d_k), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=decayed_t, src=state_t_sb * alpha_sb.T)

        # pred_v = (alpha * S)^T @ k
        pred_psum = nisa.nc_matmul(stationary=decayed_t.T, moving=k_sb)
        pred_sb = nl.ndarray((d_v, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pred_sb, src=pred_psum)

        delta_sb = nl.ndarray((d_v, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=delta_sb, src=(v_sb - pred_sb) * beta_sb)

        # Outer update S_t^T = alpha * S_{t-1}^T + delta_t @ k_t^T
        upd_psum = nisa.nc_matmul(stationary=delta_sb.T, moving=k_sb.T)
        next_state_t = nl.ndarray((d_v, d_k), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=next_state_t, src=decayed_t + upd_psum)

        # o_t = S_t^T @ q_t
        out_psum = nisa.nc_matmul(stationary=next_state_t.T, moving=q_sb)
        out_sb = nl.ndarray((1, d_v), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_sb, src=out_psum.T)

        nisa.dma_copy(dst=out_hbm, src=out_sb, oob_mode=nisa.oob_mode.skip)
        nisa.dma_transpose(
            dst=next_state_hbm,
            src=next_state_t,
            dge_mode=nisa.dge_mode.hwdge,
        )
        return out_hbm, next_state_hbm

    return nki.jit(_linear_ssm_decode_kernel)


linear_ssm_decode_nki: Any = _define_linear_ssm_decode_nki_kernel()


def simulate_linear_ssm_decode_step(
    state: NDArray[np.float32],
    q: NDArray[np.float32],
    k: NDArray[np.float32],
    v: NDArray[np.float32],
    alpha: float,
    beta: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Run real `nki.simulate` for `linear_ssm_decode_nki`. Requires official NKI SDK."""
    if not is_nki_sdk_available() or linear_ssm_decode_nki is None:
        raise RuntimeError(
            "AWS Neuron NKI SDK (`nki.simulate`) is not installed in this environment."
        )
    nki = importlib.import_module("nki")

    d_k, d_v = state.shape
    alpha_arr = np.full((d_k, 1), alpha, dtype=np.float32)
    beta_arr = np.full((d_v, 1), beta, dtype=np.float32)
    out, next_state = nki.simulate(
        linear_ssm_decode_nki,
        state,
        q.reshape(d_k, 1),
        k.reshape(d_k, 1),
        v.reshape(d_v, 1),
        alpha_arr,
        beta_arr,
    )
    return np.asarray(out, dtype=np.float32), np.asarray(next_state, dtype=np.float32)
