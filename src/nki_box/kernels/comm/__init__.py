# SPDX-License-Identifier: Apache-2.0
"""Primitive #5: NKI-Comm 1-Hop P2P Static Mailboxes & Zero-Copy POSIX SHM SPSC Ring Buffer."""

from nki_box.kernels.comm.nki_comm_p2p import (
    ORDERED_MAILBOX_BUCKETS,
    MailboxBucketSpec,
    build_snake_pp_tp_pairs,
    mailbox_bucket_table,
    mailbox_token_capacity,
    nki_comm_p2p_send_recv_nki,
    pack_into_static_mailbox,
    reference_snake_p2p_exchange,
    run_multi_rank_p2p_simulation,
    select_mailbox_bucket,
    unpack_from_static_mailbox,
)
from nki_box.kernels.comm.shm_ring import (
    RING_MAGIC,
    SENTINEL_MICROBATCH_ID,
    PosixShmSpscRing,
    SlotMetadata,
    generate_shm_name,
    verify_shm_segments_cleaned,
)

__all__ = [
    "MailboxBucketSpec",
    "ORDERED_MAILBOX_BUCKETS",
    "PosixShmSpscRing",
    "RING_MAGIC",
    "SENTINEL_MICROBATCH_ID",
    "SlotMetadata",
    "build_snake_pp_tp_pairs",
    "generate_shm_name",
    "mailbox_bucket_table",
    "mailbox_token_capacity",
    "nki_comm_p2p_send_recv_nki",
    "pack_into_static_mailbox",
    "reference_snake_p2p_exchange",
    "run_multi_rank_p2p_simulation",
    "select_mailbox_bucket",
    "unpack_from_static_mailbox",
    "verify_shm_segments_cleaned",
]
