# SPDX-License-Identifier: Apache-2.0
"""Golden oracle & multi-rank NKI simulation tests for Primitive #5 (NKI-Comm Snake PP=5 x TP=8)."""

from __future__ import annotations

import numpy as np
import pytest

from nki_box.kernels.comm import (
    build_snake_pp_tp_pairs,
    mailbox_bucket_table,
    mailbox_token_capacity,
    nki_comm_p2p_send_recv_nki,
    reference_snake_p2p_exchange,
    run_multi_rank_p2p_simulation,
    select_mailbox_bucket,
)
from nki_box.kernels.dispatch import is_nki_kernel_instance


def test_static_mailbox_bucket_selection_and_token_capacities() -> None:
    """Verify exact 1MB / 8MB / 32MB bucket selection and token capacities for BF16 activations."""
    assert select_mailbox_bucket(0) == "1MB"
    assert select_mailbox_bucket(1024 * 1024) == "1MB"
    assert select_mailbox_bucket(1024 * 1024 + 1) == "8MB"
    assert select_mailbox_bucket(8 * 1024 * 1024) == "8MB"
    assert select_mailbox_bucket(8 * 1024 * 1024 + 1) == "32MB"
    assert select_mailbox_bucket(32 * 1024 * 1024) == "32MB"
    with pytest.raises(ValueError, match="exceeds maximum static mailbox bucket"):
        select_mailbox_bucket(32 * 1024 * 1024 + 1)

    # Hidden size 8192 in BF16 (2 bytes) = 16 KiB per token:
    # 1MB -> 64 tokens, 8MB -> 512 tokens, 32MB -> 2048 tokens
    table = mailbox_bucket_table(hidden_size=8192, dtype_bytes=2)
    assert table["1MB"].max_tokens == 64
    assert table["8MB"].max_tokens == 512
    assert table["32MB"].max_tokens == 2048
    assert mailbox_token_capacity("1MB", hidden_size=4096, dtype_bytes=2) == 128


def test_snake_pp5_tp8_world40_p2p_exchange_oracle() -> None:
    """Verify 1-hop Snake PP=5 x TP=8 (world_size=40) static mailbox delivery across all 40 ranks."""
    pairs = build_snake_pp_tp_pairs(pp_degree=5, tp_degree=8, wrap_ring=False)
    assert len(pairs) == 4 * 8  # 4 inter-stage boundaries x 8 TP ranks = 32 links
    # Every link preserves TP rank identity and advances stage by exactly +1
    for src, dst in pairs:
        assert dst - src == 8
        assert src % 8 == dst % 8

    rng = np.random.default_rng(40)
    rank_buffers = {
        rank: np.full((8, 64), float(rank + 1), dtype=np.float32) + rng.uniform(0, 1e-3, (8, 64)).astype(np.float32)
        for rank in range(40)
    }
    received, bucket = reference_snake_p2p_exchange(rank_buffers, pp_degree=5, tp_degree=8)
    assert bucket == "1MB"
    # Stage 0 ranks (0..7) receive zero buffers when wrap_ring=False; stages 1..4 receive exact src
    for rank in range(8):
        assert np.all(received[rank] == 0.0)
    for dst in range(8, 40):
        np.testing.assert_array_equal(received[dst], rank_buffers[dst - 8])


@pytest.mark.nki_sdk
def test_nki_multi_rank_simulate_snake_p2p(require_nki_sim: None) -> None:
    """Real `nki.multi_rank_simulate` test for Snake PP=2 x TP=2 (`world_size=4` CI RAM budget)."""
    del require_nki_sim
    assert is_nki_kernel_instance(nki_comm_p2p_send_recv_nki)

    rank_inputs = [np.full((16, 64), float(r + 1), dtype=np.float32) for r in range(4)]
    outputs = run_multi_rank_p2p_simulation(rank_inputs, pp_degree=2, tp_degree=2, wrap_ring=True)
    assert len(outputs) == 4
    # With wrap_ring=True, pairs are (0->2), (1->3), (2->0), (3->1)
    np.testing.assert_allclose(outputs[2], rank_inputs[0])
    np.testing.assert_allclose(outputs[3], rank_inputs[1])
    np.testing.assert_allclose(outputs[0], rank_inputs[2])
    np.testing.assert_allclose(outputs[1], rank_inputs[3])
