# SPDX-License-Identifier: Apache-2.0
"""Primitive #3: Single-step Gated DeltaNet NKI decode kernel + DeltaNet/Mamba-2 NumPy oracles.

Kernel scope boundary:
  - `_linear_ssm_decode_kernel` (`@nki.jit`) implements single-step Gated DeltaNet recurrent
    forward decode only, using `nisa.nc_transpose` and `nisa.nc_matmul` inside SBUF.
  - It is NOT a full Mamba-2 SSM NKI kernel and does NOT include a backward pass; chunkwise
    WY prefill and Mamba-2 SSD exist in this module strictly as NumPy reference oracles.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from nki_box.contracts.hardware import SiliconGen
from nki_box.contracts.kernel import AllocatorMode
from nki_box.kernels.dispatch import build_compile_config, is_nki_sdk_available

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


_LINEAR_SSM_KERNEL_CACHE: dict[AllocatorMode, Any] = {}


def _define_linear_ssm_decode_nki_kernel(
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> Any:
    """Construct `@nki.jit(compile_config=...)` single-step Gated DeltaNet decode kernel (`nisa.nc_transpose`)."""
    if not is_nki_sdk_available():
        return None

    nki = importlib.import_module("nki")
    nisa = importlib.import_module("nki.isa")
    nl = importlib.import_module("nki.language")
    compile_cfg = build_compile_config(allocator_mode, target=SiliconGen.TRN2)

    def _linear_ssm_decode_kernel(
        state_hbm: Any,
        q_hbm: Any,
        k_hbm: Any,
        v_hbm: Any,
        alpha: float,
        beta: float,
    ) -> tuple[Any, Any]:
        """Single-step Gated DeltaNet forward decode kernel in SBUF using `nisa.nc_transpose`.

        Scope: forward-only single-token Gated DeltaNet recurrence for one `(D_k, D_v)` state tile.
        Does not implement full Mamba-2 SSM or backward-pass gradients.
        """
        d_k, d_v = state_hbm.shape  # (128, 128) or (64, 64)
        state_sb = nl.ndarray((d_k, d_v), dtype=nl.float32, buffer=nl.sbuf)
        q_f32_sb = nl.ndarray((d_k, 1), dtype=nl.float32, buffer=nl.sbuf)
        k_f32_sb = nl.ndarray((d_k, 1), dtype=nl.float32, buffer=nl.sbuf)
        v_sb = nl.ndarray((d_v, 1), dtype=nl.float32, buffer=nl.sbuf)

        nisa.dma_copy(dst=state_sb, src=state_hbm)
        nisa.dma_copy(dst=q_f32_sb, src=q_hbm)
        nisa.dma_copy(dst=k_f32_sb, src=k_hbm)
        nisa.dma_copy(dst=v_sb, src=v_hbm)

        q_sb = nl.ndarray((d_k, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        k_sb = nl.ndarray((d_k, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=q_sb, src=q_f32_sb)
        nisa.tensor_copy(dst=k_sb, src=k_f32_sb)

        # S_decayed = alpha * S_{t-1}
        decayed_f32 = nl.ndarray((d_k, d_v), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=decayed_f32, data=state_sb, op0=nl.multiply, operand0=alpha)
        decayed_bf16 = nl.ndarray((d_k, d_v), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=decayed_bf16, src=decayed_f32)

        # pred_v = decayed^T @ k -> (d_v, 1)
        pred_psum = nl.ndarray((d_v, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=pred_psum, stationary=decayed_bf16, moving=k_sb, accumulate=False)
        pred_sb = nl.ndarray((d_v, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pred_sb, src=pred_psum)

        # delta = beta * (v - pred_v) -> (d_v, 1)
        err_sb = nl.ndarray((d_v, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=err_sb, data1=v_sb, data2=pred_sb, op=nl.subtract)
        delta_f32 = nl.ndarray((d_v, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=delta_f32, data=err_sb, op0=nl.multiply, operand0=beta)
        delta_bf16 = nl.ndarray((d_v, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=delta_bf16, src=delta_f32)

        # Transpose k (d_k, 1) -> (1, d_k) and delta (d_v, 1) -> (1, d_v) via nisa.nc_transpose
        k_t_psum = nl.ndarray((1, d_k), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=k_t_psum, data=k_sb)
        k_t_sb = nl.ndarray((1, d_k), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=k_t_sb, src=k_t_psum)

        delta_t_psum = nl.ndarray((1, d_v), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=delta_t_psum, data=delta_bf16)
        delta_t_sb = nl.ndarray((1, d_v), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=delta_t_sb, src=delta_t_psum)

        # Outer product k @ delta^T = k_t_sb.T @ delta_t_sb -> (d_k, d_v)
        upd_psum = nl.ndarray((d_k, d_v), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=upd_psum, stationary=k_t_sb, moving=delta_t_sb, accumulate=False)
        upd_sb = nl.ndarray((d_k, d_v), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=upd_sb, src=upd_psum)

        next_state_f32 = nl.ndarray((d_k, d_v), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=next_state_f32, data1=decayed_f32, data2=upd_sb, op=nl.add)
        next_state_bf16 = nl.ndarray((d_k, d_v), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=next_state_bf16, src=next_state_f32)

        # o_t = next_state^T @ q -> (d_v, 1)
        out_psum = nl.ndarray((d_v, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=out_psum, stationary=next_state_bf16, moving=q_sb, accumulate=False)
        out_sb = nl.ndarray((d_v, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_sb, src=out_psum)

        out_hbm = nl.ndarray((d_v, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        next_state_hbm = nl.ndarray((d_k, d_v), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out_hbm, src=out_sb)
        nisa.dma_copy(dst=next_state_hbm, src=next_state_f32)
        return out_hbm, next_state_hbm

    return nki.jit(compile_config=compile_cfg)(_linear_ssm_decode_kernel)


def get_linear_ssm_decode_nki_kernel(
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> Any:
    """Return cached `@nki.jit(compile_config=...)` single-step Gated DeltaNet decode kernel."""
    if not is_nki_sdk_available():
        return None
    if allocator_mode not in _LINEAR_SSM_KERNEL_CACHE:
        _LINEAR_SSM_KERNEL_CACHE[allocator_mode] = _define_linear_ssm_decode_nki_kernel(
            allocator_mode
        )
    return _LINEAR_SSM_KERNEL_CACHE[allocator_mode]


linear_ssm_decode_nki: Any = get_linear_ssm_decode_nki_kernel(AllocatorMode.COLORING)


def simulate_linear_ssm_decode_step(
    state: NDArray[np.float32],
    q: NDArray[np.float32],
    k: NDArray[np.float32],
    v: NDArray[np.float32],
    alpha: float,
    beta: float,
    *,
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Run real `nki.simulate` for single-step Gated DeltaNet decode (`linear_ssm_decode_nki`)."""
    kernel = get_linear_ssm_decode_nki_kernel(allocator_mode)
    if not is_nki_sdk_available() or kernel is None:
        raise RuntimeError(
            "AWS Neuron NKI SDK (`nki.simulate`) is not installed in this environment."
        )
    nki = importlib.import_module("nki")

    d_k, d_v = state.shape
    sim_fn = nki.simulate(kernel)
    out, next_state = sim_fn(
        np.ascontiguousarray(state.astype(np.float32)),
        np.ascontiguousarray(q.reshape(d_k, 1).astype(np.float32)),
        np.ascontiguousarray(k.reshape(d_k, 1).astype(np.float32)),
        np.ascontiguousarray(v.reshape(d_v, 1).astype(np.float32)),
        float(alpha),
        float(beta),
    )
    return np.asarray(out, dtype=np.float32).reshape(1, d_v), np.asarray(next_state, dtype=np.float32)
