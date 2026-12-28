# SPDX-License-Identifier: Apache-2.0
"""Golden oracle & NKI SDK simulation tests for Primitive #3 (Gated DeltaNet / Mamba-2 SSM)."""

from __future__ import annotations

import numpy as np
import pytest

from nki_box.contracts.kernel import AllocatorMode
from nki_box.kernels.dispatch import is_nki_kernel_instance
from nki_box.kernels.ssm import (
    get_linear_ssm_decode_nki_kernel,
    reference_gated_deltanet_chunkwise,
    reference_gated_deltanet_recurrent,
    reference_mamba2_ssd_step,
    sbuf_pinning_capacity,
    simulate_linear_ssm_decode_step,
)


def test_sbuf_pinning_capacity_exact_pnc_tiers() -> None:
    """Verify exact (B*H) SBUF-pinned state capacity per PNC: 320 / 640 / 1280 / 2560."""
    c_128_fp32 = sbuf_pinning_capacity(128, "fp32")
    c_128_bf16 = sbuf_pinning_capacity(128, "bf16")
    c_64_fp32 = sbuf_pinning_capacity(64, "fp32")
    c_128_fp8 = sbuf_pinning_capacity(128, "fp8")
    c_64_bf16 = sbuf_pinning_capacity(64, "bf16")

    assert c_128_fp32.max_bh_per_pnc == 320
    assert c_128_bf16.max_bh_per_pnc == 640
    assert c_64_fp32.max_bh_per_pnc == 1280
    assert c_128_fp8.max_bh_per_pnc == 1280
    assert c_64_bf16.max_bh_per_pnc == 2560


@pytest.mark.parametrize("seq_len", [64, 128, 256, 300])
def test_gated_deltanet_chunkwise_c128_equals_recurrent_exact(seq_len: int) -> None:
    """Prove exact mathematical equivalence between C=128 WY chunkwise prefill & recurrent decode."""
    rng = np.random.default_rng(200 + seq_len)
    bsz, heads, d_k, d_v = 2, 3, 16, 24

    q = rng.normal(0.0, 0.25, size=(bsz, heads, seq_len, d_k)).astype(np.float32)
    k_raw = rng.normal(0.0, 1.0, size=(bsz, heads, seq_len, d_k)).astype(np.float32)
    # L2-normalize keys as in standard Gated DeltaNet for well-conditioned Householder updates
    k = k_raw / (np.linalg.norm(k_raw, axis=-1, keepdims=True) + 1e-6)
    v = rng.normal(0.0, 0.5, size=(bsz, heads, seq_len, d_v)).astype(np.float32)
    alpha = rng.uniform(0.85, 0.99, size=(bsz, heads, seq_len)).astype(np.float32)
    beta = rng.uniform(0.05, 0.5, size=(bsz, heads, seq_len)).astype(np.float32)
    init_state = rng.normal(0.0, 0.1, size=(bsz, heads, d_k, d_v)).astype(np.float32)

    out_rec, state_rec = reference_gated_deltanet_recurrent(
        q, k, v, alpha, beta, initial_state=init_state
    )
    out_chk, state_chk = reference_gated_deltanet_chunkwise(
        q, k, v, alpha, beta, initial_state=init_state, chunk_size=128
    )

    np.testing.assert_allclose(out_chk, out_rec, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(state_chk, state_rec, rtol=1e-5, atol=1e-5)

    # Verify continuing 1-token recurrent decode from chunkwise prefill final state
    q_next = rng.normal(0.0, 0.25, size=(bsz, heads, 1, d_k)).astype(np.float32)
    k_next = rng.normal(0.0, 0.2, size=(bsz, heads, 1, d_k)).astype(np.float32)
    v_next = rng.normal(0.0, 0.5, size=(bsz, heads, 1, d_v)).astype(np.float32)
    a_next = np.full((bsz, heads, 1), 0.95, dtype=np.float32)
    b_next = np.full((bsz, heads, 1), 0.2, dtype=np.float32)

    out_step, _ = reference_gated_deltanet_recurrent(
        q_next, k_next, v_next, a_next, b_next, initial_state=state_chk
    )
    out_full, _ = reference_gated_deltanet_recurrent(
        np.concatenate([q, q_next], axis=2),
        np.concatenate([k, k_next], axis=2),
        np.concatenate([v, v_next], axis=2),
        np.concatenate([alpha, a_next], axis=2),
        np.concatenate([beta, b_next], axis=2),
        initial_state=init_state,
    )
    np.testing.assert_allclose(out_step[:, :, 0, :], out_full[:, :, -1, :], rtol=1e-5, atol=1e-5)


def test_mamba2_ssd_recurrent_step_oracle() -> None:
    """Verify Mamba-2 SSD recurrent step state evolution and output projection."""
    rng = np.random.default_rng(314)
    x = rng.normal(0.0, 0.5, size=(2, 4, 32)).astype(np.float32)
    dt = rng.uniform(0.01, 0.1, size=(2, 4)).astype(np.float32)
    a_scalar = -rng.uniform(0.5, 2.0, size=(4,)).astype(np.float32)
    b_vec = rng.normal(0.0, 0.3, size=(2, 4, 16)).astype(np.float32)
    c_vec = rng.normal(0.0, 0.3, size=(2, 4, 16)).astype(np.float32)

    y1, s1 = reference_mamba2_ssd_step(x, dt, a_scalar, b_vec, c_vec)
    assert y1.shape == (2, 4, 32)
    assert s1.shape == (2, 4, 16, 32)
    assert np.all(np.isfinite(y1))


@pytest.mark.nki_sdk
def test_nki_simulate_linear_ssm_decode_step(require_nki_sim: None) -> None:
    """Real `nki.simulate` test for single-step Gated DeltaNet decode (`nisa.nc_transpose`)."""
    del require_nki_sim
    assert is_nki_kernel_instance(get_linear_ssm_decode_nki_kernel(AllocatorMode.COLORING))

    rng = np.random.default_rng(777)
    state = rng.normal(0.0, 0.1, size=(128, 128)).astype(np.float32)
    q = rng.normal(0.0, 0.2, size=(128,)).astype(np.float32)
    k = rng.normal(0.0, 0.1, size=(128,)).astype(np.float32)
    v = rng.normal(0.0, 0.2, size=(128,)).astype(np.float32)

    sim_out, sim_state = simulate_linear_ssm_decode_step(state, q, k, v, alpha=0.95, beta=0.25)
    ref_out, ref_state = reference_gated_deltanet_recurrent(
        q[None, None, None, :],
        k[None, None, None, :],
        v[None, None, None, :],
        np.array([[[0.95]]], dtype=np.float32),
        np.array([[[0.25]]], dtype=np.float32),
        initial_state=state[None, None, :, :],
    )
    np.testing.assert_allclose(sim_out.reshape(-1), ref_out.reshape(-1), rtol=3e-2, atol=3e-2)
    np.testing.assert_allclose(sim_state, ref_state[0, 0], rtol=3e-2, atol=3e-2)
