# SPDX-License-Identifier: Apache-2.0
"""Topology placement, 4x4 2D Torus, and Static Mailbox contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from nki_box.contracts.hardware import ChipCoord, SiliconGen

StaticMailboxBucket = Literal["1MB", "8MB", "32MB"]

MAILBOX_BUCKET_BYTES: dict[StaticMailboxBucket, int] = {
    "1MB": 1 * 1024 * 1024,
    "8MB": 8 * 1024 * 1024,
    "32MB": 32 * 1024 * 1024,
}


class PresetKind(StrEnum):
    CANONICAL_10_4_2 = "canonical_10_4_2"
    FLAGSHIP_TP64 = "flagship_tp64"
    MULTI_MODEL_8_4_4 = "multi_model_8_4_4"
    HIGH_THROUGHPUT_16X1_DP = "high_throughput_16x1_dp"
    FLEX_MULTI_FLAGSHIP = "flex_multi_flagship"
    DEV_SINGLE_CHIP_TRN1 = "dev_single_chip_trn1"
    DEV_SINGLE_CHIP_TRN2 = "dev_single_chip_trn2"


class PoolRole(StrEnum):
    FLAGSHIP_REASONING = "flagship_reasoning"
    HIGH_THROUGHPUT_WORKHORSE = "high_throughput_workhorse"
    SHARED_ACCEL_SANDBOX = "shared_accel_sandbox"
    REPLICA_DP = "replica_dp"
    CUSTOM = "custom"


class PPTransportKind(StrEnum):
    NONE = "none"
    POSIX_SHM_STAGE_WORKERS = "posix_shm_stage_workers"
    NKI_COMM_STATIC_MAILBOX = "nki_comm_static_mailbox"


class P2PLink(BaseModel):
    src_lnc: int = Field(ge=0, le=63)
    dst_lnc: int = Field(ge=0, le=63)
    src_chip: ChipCoord
    dst_chip: ChipCoord
    torus_hops: int = Field(ge=1, le=1)
    direction: Literal["north", "south", "east", "west", "wrap_west", "wrap_east", "wrap_north", "wrap_south"]


class StagePlacement(BaseModel):
    stage_id: int = Field(ge=0)
    chips: list[ChipCoord]
    lnc_ids: list[int]
    visible_cores_env: str
    tp_replica_group: list[int]
    layer_start: int = Field(ge=0)
    layer_end: int = Field(ge=0)
    has_embed: bool = False
    has_lm_head: bool = False
    weights_gib_per_lnc: float = Field(ge=0.0)
    kv_headroom_gib_per_lnc: float
    outbound_p2p: list[P2PLink] = Field(default_factory=list)


def _default_mailbox_buckets() -> list[StaticMailboxBucket]:
    return ["1MB", "8MB", "32MB"]


class SliceAllocation(BaseModel):
    slice_id: str
    pool_id: str
    pool_role: PoolRole = PoolRole.CUSTOM
    model_id: str
    silicon: SiliconGen
    lnc_config: Literal[1, 2]
    tp_degree: Literal[1, 2, 4, 8, 16, 32, 64]
    pp_degree: int = Field(ge=1)
    cp_degree: Literal[1, 2, 4, 8] = 1
    dp_degree: int = Field(default=1, ge=1)
    pp_transport: PPTransportKind = PPTransportKind.NONE
    mailbox_buckets: list[StaticMailboxBucket] = Field(default_factory=_default_mailbox_buckets)
    min_microbatches: int = Field(default=1, ge=1)
    visible_cores_env: str
    lnc_share_ratio: float = Field(gt=0.0, le=1.0)
    total_hbm_gib: float = Field(gt=0.0)
    stages: list[StagePlacement]


class PlacementPlan(BaseModel):
    plan_id: str
    preset: PresetKind
    hardware_profile: str
    silicon: SiliconGen
    lnc_config: Literal[1, 2]
    total_chips: int = Field(ge=1)
    total_lncs: int = Field(ge=1)
    slices: list[SliceAllocation]
    free_chips: list[ChipCoord] = Field(default_factory=list)
    unallocated_lnc_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    invariants_verified: dict[str, bool]
    notes: list[str] = Field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return bool(self.invariants_verified) and all(self.invariants_verified.values())
