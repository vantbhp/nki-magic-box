# SPDX-License-Identifier: Apache-2.0
"""Adaptive Topology Planner solver for 4x4 2D Torus and single-chip Trainium instances."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, cast

from nki_box.contracts.archetype import ModelMetadata
from nki_box.contracts.hardware import (
    ChipCoord,
    HardwareProfile,
    TopologyKind,
    load_hardware_profile,
)
from nki_box.contracts.ir import PoolConfig, StackConfig
from nki_box.contracts.placement import (
    P2PLink,
    PlacementPlan,
    PoolRole,
    PPTransportKind,
    PresetKind,
    SliceAllocation,
    StagePlacement,
    StaticMailboxBucket,
)
from nki_box.planner.invariants import verify_plan
from nki_box.planner.memory_model import (
    estimate_stage_weights_gib_per_lnc,
    get_default_model_metadata,
)
from nki_box.planner.stage_partitioner import partition_layers_dp
from nki_box.planner.torus import (
    chips_to_lnc_ids,
    coord_from_chip_id,
    direction_between,
    format_visible_cores,
    torus_distance,
)

TPDegree = Literal[1, 2, 4, 8, 16, 32, 64]
CPDegree = Literal[1, 2, 4, 8]

# Exact verified 4x4 2D Torus coordinates for CANONICAL_10_4_2:
# Pool B (Row 0): c0, c1, c2, c3 -> "0-15" (TP=16)
# Pool C (Row 1 East): c6, c7 -> "24-31" (TP=8 or 2xTP=4)
# Pool A (PP=5 x TP=8 Snake):
#   S0: [c4=(1,0), c5=(1,1)] "16-23" -> S1 South (c4->c8, c5->c9)
#   S1: [c8=(2,0), c9=(2,1)] "32-39" -> S2 South (c8->c12, c9->c13)
#   S2: [c12=(3,0), c13=(3,1)] "48-55" -> S3 (c12->c15 wrap_west d=1, c13->c14 east d=1)
#   S3: [c15=(3,3), c14=(3,2)] "56-63" (LNC rank order [60..63, 56..59]) -> S4 North (c15->c11, c14->c10)
#   S4: [c11=(2,3), c10=(2,2)] "40-47" (LNC rank order [44..47, 40..43])
_CANONICAL_POOL_A_STAGES: tuple[tuple[ChipCoord, ChipCoord], ...] = (
    (ChipCoord(row=1, col=0), ChipCoord(row=1, col=1)),
    (ChipCoord(row=2, col=0), ChipCoord(row=2, col=1)),
    (ChipCoord(row=3, col=0), ChipCoord(row=3, col=1)),
    (ChipCoord(row=3, col=3), ChipCoord(row=3, col=2)),
    (ChipCoord(row=2, col=3), ChipCoord(row=2, col=2)),
)
_CANONICAL_POOL_B_CHIPS: tuple[ChipCoord, ...] = (
    ChipCoord(row=0, col=0),
    ChipCoord(row=0, col=1),
    ChipCoord(row=0, col=2),
    ChipCoord(row=0, col=3),
)
_CANONICAL_POOL_C_CHIPS: tuple[ChipCoord, ...] = (
    ChipCoord(row=1, col=2),
    ChipCoord(row=1, col=3),
)


class PlacementVerificationError(RuntimeError):
    """Raised when strict verification fails on a solved PlacementPlan."""

    def __init__(self, plan: PlacementPlan) -> None:
        self.plan = plan
        failed = [k for k, ok in plan.invariants_verified.items() if not ok]
        super().__init__(
            f"PlacementPlan '{plan.plan_id}' failed invariants: {', '.join(failed)}"
        )


def _as_tp_degree(value: int) -> TPDegree:
    if value not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError(f"TP degree must be a power of 2 in {{1,2,4,8,16,32,64}}, got {value}")
    return cast(TPDegree, value)


def _default_hw_for_preset(preset: PresetKind) -> HardwareProfile:
    if preset == PresetKind.DEV_SINGLE_CHIP_TRN1:
        return load_hardware_profile("trn1_2xlarge")
    if preset == PresetKind.DEV_SINGLE_CHIP_TRN2:
        return load_hardware_profile("trn2_3xlarge")
    return load_hardware_profile("trn2_48xlarge")


def _require_4x4_torus(hw: HardwareProfile, preset: PresetKind) -> None:
    if hw.topology_kind != TopologyKind.TORUS_2D_4X4 or hw.chips != 16:
        raise ValueError(
            f"Preset '{preset.value}' requires a 16-chip 4x4 2D Torus hardware profile, "
            f"got '{hw.profile_id}' ({hw.chips} chips, {hw.topology_kind.value})"
        )


def _build_p2p_links(
    src_lncs: Sequence[int],
    dst_lncs: Sequence[int],
    hw: HardwareProfile,
) -> list[P2PLink]:
    if len(src_lncs) != len(dst_lncs):
        raise ValueError(
            f"Stage rank count mismatch for P2P linking: {len(src_lncs)} vs {len(dst_lncs)}"
        )
    links: list[P2PLink] = []
    for src_lnc, dst_lnc in zip(src_lncs, dst_lncs, strict=True):
        src_chip = coord_from_chip_id(
            src_lnc // hw.lncs_per_chip,
            cols=hw.torus_cols,
            rows=hw.torus_rows,
        )
        dst_chip = coord_from_chip_id(
            dst_lnc // hw.lncs_per_chip,
            cols=hw.torus_cols,
            rows=hw.torus_rows,
        )
        hops = torus_distance(src_chip, dst_chip, rows=hw.torus_rows, cols=hw.torus_cols)
        direction = direction_between(src_chip, dst_chip, rows=hw.torus_rows, cols=hw.torus_cols)
        links.append(
            P2PLink(
                src_lnc=src_lnc,
                dst_lnc=dst_lnc,
                src_chip=src_chip,
                dst_chip=dst_chip,
                torus_hops=hops,
                direction=direction,
            )
        )
    return links


def _build_slice(
    *,
    slice_id: str,
    pool_id: str,
    pool_role: PoolRole,
    model: ModelMetadata,
    stage_chip_groups: Sequence[Sequence[ChipCoord]],
    hw: HardwareProfile,
    pp_transport: PPTransportKind = PPTransportKind.NONE,
    mailbox_buckets: list[StaticMailboxBucket] | None = None,
    min_microbatches: int = 1,
    dp_degree: int = 1,
    cp_degree: CPDegree = 1,
    tp_degree_override: int | None = None,
) -> SliceAllocation:
    pp_degree = len(stage_chip_groups)
    if pp_degree < 1:
        raise ValueError(f"Slice '{slice_id}' must contain at least one stage")

    first_stage_chips = stage_chip_groups[0]
    stage_lnc_count = len(first_stage_chips) * hw.lncs_per_chip
    for idx, grp in enumerate(stage_chip_groups):
        grp_lncs = len(grp) * hw.lncs_per_chip
        if grp_lncs != stage_lnc_count:
            raise ValueError(
                f"Inconsistent LNC count across stages in slice '{slice_id}': "
                f"stage 0 has {stage_lnc_count}, stage {idx} has {grp_lncs}"
            )

    if tp_degree_override is not None:
        tp_degree = _as_tp_degree(tp_degree_override)
        if tp_degree > stage_lnc_count or stage_lnc_count % tp_degree != 0:
            raise ValueError(
                f"Requested tp_degree={tp_degree} does not divide stage LNC count "
                f"{stage_lnc_count} for slice '{slice_id}'"
            )
        if tp_degree != stage_lnc_count and tp_degree * dp_degree != stage_lnc_count:
            raise ValueError(
                f"Intra-slice DP requires tp*dp == stage LNCs ({stage_lnc_count}), "
                f"got tp={tp_degree}, dp={dp_degree} for slice '{slice_id}'"
            )
    else:
        tp_degree = _as_tp_degree(stage_lnc_count)

    layer_spans = partition_layers_dp(model.num_hidden_layers, pp_degree)
    stage_lnc_lists = [chips_to_lnc_ids(grp, hw.lncs_per_chip) for grp in stage_chip_groups]

    stages: list[StagePlacement] = []
    for stage_idx, (chips, lnc_ids, (l_start, l_end)) in enumerate(
        zip(stage_chip_groups, stage_lnc_lists, layer_spans, strict=True)
    ):
        has_embed = stage_idx == 0
        has_lm_head = stage_idx == pp_degree - 1
        stage_layers = l_end - l_start
        weights_gib = estimate_stage_weights_gib_per_lnc(
            model=model,
            tp_degree=tp_degree,
            stage_layers=stage_layers,
            has_embed=has_embed,
            has_lm_head=has_lm_head,
        )
        kv_headroom = round(hw.usable_hbm_gib_per_lnc - weights_gib, 4)

        outbound: list[P2PLink] = []
        if stage_idx < pp_degree - 1:
            outbound = _build_p2p_links(lnc_ids, stage_lnc_lists[stage_idx + 1], hw)

        stages.append(
            StagePlacement(
                stage_id=stage_idx,
                chips=list(chips),
                lnc_ids=lnc_ids,
                visible_cores_env=format_visible_cores(lnc_ids),
                tp_replica_group=list(lnc_ids[:tp_degree]),
                layer_start=l_start,
                layer_end=l_end,
                has_embed=has_embed,
                has_lm_head=has_lm_head,
                weights_gib_per_lnc=weights_gib,
                kv_headroom_gib_per_lnc=kv_headroom,
                outbound_p2p=outbound,
            )
        )

    all_slice_lncs = [lnc for stage in stages for lnc in stage.lnc_ids]
    all_slice_chips = [chip for stage in stages for chip in stage.chips]
    effective_transport = pp_transport if pp_degree > 1 else PPTransportKind.NONE
    effective_mb = max(min_microbatches, pp_degree) if pp_degree > 1 else 1
    buckets: list[StaticMailboxBucket] = (
        list(mailbox_buckets) if mailbox_buckets is not None else ["1MB", "8MB", "32MB"]
    )

    return SliceAllocation(
        slice_id=slice_id,
        pool_id=pool_id,
        pool_role=pool_role,
        model_id=model.model_id,
        silicon=hw.silicon,
        lnc_config=hw.default_lnc,
        tp_degree=tp_degree,
        pp_degree=pp_degree,
        cp_degree=cp_degree,
        dp_degree=dp_degree,
        pp_transport=effective_transport,
        mailbox_buckets=buckets,
        min_microbatches=effective_mb,
        visible_cores_env=format_visible_cores(all_slice_lncs),
        lnc_share_ratio=len(all_slice_lncs) / float(hw.total_lncs),
        total_hbm_gib=round(len(all_slice_chips) * hw.hbm_gib_per_chip, 4),
        stages=stages,
    )


def _finalize_plan(
    *,
    plan_id: str,
    preset: PresetKind,
    hw: HardwareProfile,
    slices: list[SliceAllocation],
    notes: list[str],
    strict: bool = False,
) -> PlacementPlan:
    allocated_chip_ids = {
        chip.chip_id for slc in slices for stage in slc.stages for chip in stage.chips
    }
    allocated_lnc_count = sum(len(stage.lnc_ids) for slc in slices for stage in slc.stages)
    free_chips = [
        coord_from_chip_id(cid, cols=hw.torus_cols, rows=hw.torus_rows)
        for cid in range(hw.chips)
        if cid not in allocated_chip_ids
    ]
    unallocated_ratio = (hw.total_lncs - allocated_lnc_count) / float(hw.total_lncs)

    draft = PlacementPlan(
        plan_id=plan_id,
        preset=preset,
        hardware_profile=hw.profile_id,
        silicon=hw.silicon,
        lnc_config=hw.default_lnc,
        total_chips=hw.chips,
        total_lncs=hw.total_lncs,
        slices=slices,
        free_chips=free_chips,
        unallocated_lnc_ratio=unallocated_ratio,
        invariants_verified={},
        notes=list(notes),
    )
    verified = verify_plan(draft, hw)

    final_notes = list(notes)
    if not verified["HBM_fit"]:
        for slc in slices:
            for stage in slc.stages:
                if stage.kv_headroom_gib_per_lnc <= 0.0:
                    final_notes.append(
                        f"HBM_fit FAILED on {slc.slice_id} stage {stage.stage_id} "
                        f"({slc.model_id}): weights={stage.weights_gib_per_lnc:.2f} GiB/LNC + "
                        f"reserve={hw.runtime_reserve_gib_per_lnc:.2f} GiB/LNC exceeds "
                        f"{hw.hbm_gib_per_lnc:.2f} GiB/LNC "
                        f"(kv_headroom={stage.kv_headroom_gib_per_lnc:.2f} GiB/LNC)."
                    )

    plan = draft.model_copy(update={"invariants_verified": verified, "notes": final_notes})
    if strict and not plan.is_valid:
        raise PlacementVerificationError(plan)
    return plan


def _solve_canonical_10_4_2(
    *,
    hw: HardwareProfile,
    models: Sequence[ModelMetadata],
    transport: PPTransportKind,
    pool_ids: tuple[str, str, str] = ("pool_a", "pool_b", "pool_c"),
    pool_c_tp: int | None = None,
    pool_c_dp: int = 1,
    mailbox_buckets: list[StaticMailboxBucket] | None = None,
    min_microbatches: int = 5,
    plan_id: str = "plan-canonical-10-4-2",
    strict: bool = False,
) -> PlacementPlan:
    _require_4x4_torus(hw, PresetKind.CANONICAL_10_4_2)
    model_a = models[0] if len(models) >= 1 else get_default_model_metadata("Amazon-FMR/Ergo")
    model_b = models[1] if len(models) >= 2 else get_default_model_metadata("Workhorse-70B-FP8")
    model_c = models[2] if len(models) >= 3 else get_default_model_metadata("Qwen4-35B-A3B")

    slice_a = _build_slice(
        slice_id=f"{pool_ids[0]}_snake_pp5_tp8",
        pool_id=pool_ids[0],
        pool_role=PoolRole.FLAGSHIP_REASONING,
        model=model_a,
        stage_chip_groups=_CANONICAL_POOL_A_STAGES,
        hw=hw,
        pp_transport=transport,
        mailbox_buckets=mailbox_buckets,
        min_microbatches=min_microbatches,
    )
    slice_b = _build_slice(
        slice_id=f"{pool_ids[1]}_row0_tp16",
        pool_id=pool_ids[1],
        pool_role=PoolRole.HIGH_THROUGHPUT_WORKHORSE,
        model=model_b,
        stage_chip_groups=(_CANONICAL_POOL_B_CHIPS,),
        hw=hw,
    )

    slices: list[SliceAllocation] = [slice_a, slice_b]
    pool_c_total_lncs = len(_CANONICAL_POOL_C_CHIPS) * hw.lncs_per_chip
    if pool_c_dp == 2 and (pool_c_tp is None or pool_c_tp == hw.lncs_per_chip):
        for dp_idx, chip in enumerate(_CANONICAL_POOL_C_CHIPS):
            slices.append(
                _build_slice(
                    slice_id=f"{pool_ids[2]}_dp{dp_idx}_tp{hw.lncs_per_chip}",
                    pool_id=pool_ids[2],
                    pool_role=PoolRole.SHARED_ACCEL_SANDBOX,
                    model=model_c,
                    stage_chip_groups=((chip,),),
                    hw=hw,
                    dp_degree=2,
                )
            )
    elif pool_c_dp > 1:
        if pool_c_total_lncs % pool_c_dp != 0:
            raise ValueError(
                f"Pool C on {len(_CANONICAL_POOL_C_CHIPS)} chips ({pool_c_total_lncs} LNCs) "
                f"cannot evenly divide dp={pool_c_dp}"
            )
        effective_tp = pool_c_tp if pool_c_tp is not None else (pool_c_total_lncs // pool_c_dp)
        if effective_tp * pool_c_dp != pool_c_total_lncs:
            raise ValueError(
                f"Pool C parallelism mismatch on {pool_c_total_lncs} LNCs: "
                f"tp={effective_tp} * dp={pool_c_dp} != {pool_c_total_lncs}"
            )
        slices.append(
            _build_slice(
                slice_id=f"{pool_ids[2]}_row1e_tp{effective_tp}_dp{pool_c_dp}",
                pool_id=pool_ids[2],
                pool_role=PoolRole.SHARED_ACCEL_SANDBOX,
                model=model_c,
                stage_chip_groups=(_CANONICAL_POOL_C_CHIPS,),
                hw=hw,
                dp_degree=pool_c_dp,
                tp_degree_override=effective_tp,
            )
        )
    elif pool_c_tp is not None and pool_c_tp != pool_c_total_lncs:
        if pool_c_total_lncs % pool_c_tp != 0:
            raise ValueError(
                f"Pool C on {pool_c_total_lncs} LNCs cannot satisfy tp={pool_c_tp}"
            )
        inferred_dp = pool_c_total_lncs // pool_c_tp
        slices.append(
            _build_slice(
                slice_id=f"{pool_ids[2]}_row1e_tp{pool_c_tp}_dp{inferred_dp}",
                pool_id=pool_ids[2],
                pool_role=PoolRole.SHARED_ACCEL_SANDBOX,
                model=model_c,
                stage_chip_groups=(_CANONICAL_POOL_C_CHIPS,),
                hw=hw,
                dp_degree=inferred_dp,
                tp_degree_override=pool_c_tp,
            )
        )
    else:
        slices.append(
            _build_slice(
                slice_id=f"{pool_ids[2]}_row1e_tp{pool_c_total_lncs}",
                pool_id=pool_ids[2],
                pool_role=PoolRole.SHARED_ACCEL_SANDBOX,
                model=model_c,
                stage_chip_groups=(_CANONICAL_POOL_C_CHIPS,),
                hw=hw,
            )
        )

    notes = [
        "CANONICAL_10_4_2 verified 4x4 2D Torus Snake: Pool A S2->S3 uses c12->c15 (wrap_west d=1) and c13->c14 (east d=1).",
        f"Pool A inter-stage PP transport: {transport.value} (min_microbatches={max(min_microbatches, 5)}).",
    ]
    return _finalize_plan(
        plan_id=plan_id,
        preset=PresetKind.CANONICAL_10_4_2,
        hw=hw,
        slices=slices,
        notes=notes,
        strict=strict,
    )


def _solve_flagship_tp64(
    *,
    hw: HardwareProfile,
    models: Sequence[ModelMetadata],
    pool_id: str = "pool_flagship",
    plan_id: str = "plan-flagship-tp64",
    strict: bool = False,
) -> PlacementPlan:
    _require_4x4_torus(hw, PresetKind.FLAGSHIP_TP64)
    model = models[0] if models else get_default_model_metadata("Amazon-FMR/Ergo")
    all_chips = tuple(
        coord_from_chip_id(cid, cols=hw.torus_cols, rows=hw.torus_rows) for cid in range(16)
    )
    cp_degree: CPDegree = 8 if model.max_position_embeddings >= 524288 else 1
    slc = _build_slice(
        slice_id=f"{pool_id}_tp64",
        pool_id=pool_id,
        pool_role=PoolRole.FLAGSHIP_REASONING,
        model=model,
        stage_chip_groups=(all_chips,),
        hw=hw,
        cp_degree=cp_degree,
    )
    notes = [
        "FLAGSHIP_TP64 allocates all 16 chips (0-63, TP=64) to a single flagship model.",
        "Optional CP=8 context-parallelism supported on 64 LNCs for 1M-token context windows.",
    ]
    return _finalize_plan(
        plan_id=plan_id,
        preset=PresetKind.FLAGSHIP_TP64,
        hw=hw,
        slices=[slc],
        notes=notes,
        strict=strict,
    )


def _solve_multi_model_8_4_4(
    *,
    hw: HardwareProfile,
    models: Sequence[ModelMetadata],
    pool_ids: tuple[str, str, str] = ("pool_row01", "pool_row2", "pool_row3"),
    plan_id: str = "plan-multi-model-8-4-4",
    strict: bool = False,
) -> PlacementPlan:
    _require_4x4_torus(hw, PresetKind.MULTI_MODEL_8_4_4)
    m0 = models[0] if len(models) >= 1 else get_default_model_metadata("DeepSeek-V3")
    m1 = models[1] if len(models) >= 2 else get_default_model_metadata("GLM-MoE")
    m2 = models[2] if len(models) >= 3 else get_default_model_metadata("Workhorse-70B-FP8")

    row01 = tuple(coord_from_chip_id(cid) for cid in range(0, 8))
    row2 = tuple(coord_from_chip_id(cid) for cid in range(8, 12))
    row3 = tuple(coord_from_chip_id(cid) for cid in range(12, 16))

    slices = [
        _build_slice(
            slice_id=f"{pool_ids[0]}_tp32",
            pool_id=pool_ids[0],
            pool_role=PoolRole.FLAGSHIP_REASONING,
            model=m0,
            stage_chip_groups=(row01,),
            hw=hw,
        ),
        _build_slice(
            slice_id=f"{pool_ids[1]}_tp16",
            pool_id=pool_ids[1],
            pool_role=PoolRole.HIGH_THROUGHPUT_WORKHORSE,
            model=m1,
            stage_chip_groups=(row2,),
            hw=hw,
        ),
        _build_slice(
            slice_id=f"{pool_ids[2]}_tp16",
            pool_id=pool_ids[2],
            pool_role=PoolRole.SHARED_ACCEL_SANDBOX,
            model=m2,
            stage_chip_groups=(row3,),
            hw=hw,
        ),
    ]
    notes = [
        "MULTI_MODEL_8_4_4 row-striped layout: Row 0-1 (0-31, TP=32) + Row 2 (32-47, TP=16) + Row 3 (48-63, TP=16)."
    ]
    return _finalize_plan(
        plan_id=plan_id,
        preset=PresetKind.MULTI_MODEL_8_4_4,
        hw=hw,
        slices=slices,
        notes=notes,
        strict=strict,
    )


def _solve_high_throughput_16x1_dp(
    *,
    hw: HardwareProfile,
    models: Sequence[ModelMetadata],
    pool_assignments: Sequence[tuple[str, PoolRole, ModelMetadata]] | None = None,
    plan_id: str = "plan-high-throughput-16x1-dp",
    strict: bool = False,
) -> PlacementPlan:
    _require_4x4_torus(hw, PresetKind.HIGH_THROUGHPUT_16X1_DP)

    slices: list[SliceAllocation] = []
    if pool_assignments is not None:
        if len(pool_assignments) > 16:
            raise ValueError(
                f"HIGH_THROUGHPUT_16X1_DP supports at most 16 single-chip slices, got {len(pool_assignments)}"
            )
        dp_total = len(pool_assignments)
        for chip_id, (pool_id, role, model) in enumerate(pool_assignments):
            chip = coord_from_chip_id(chip_id)
            slices.append(
                _build_slice(
                    slice_id=f"{pool_id}_c{chip_id:02d}_tp4",
                    pool_id=pool_id,
                    pool_role=role,
                    model=model,
                    stage_chip_groups=((chip,),),
                    hw=hw,
                    dp_degree=dp_total,
                )
            )
    else:
        default_models = (
            list(models) if models else [get_default_model_metadata("Qwen4-35B-A3B")]
        )
        for chip_id in range(16):
            model = default_models[chip_id % len(default_models)]
            chip = coord_from_chip_id(chip_id)
            slices.append(
                _build_slice(
                    slice_id=f"dp_{chip_id:02d}_tp4",
                    pool_id=f"pool_dp_{chip_id:02d}",
                    pool_role=PoolRole.REPLICA_DP,
                    model=model,
                    stage_chip_groups=((chip,),),
                    hw=hw,
                    dp_degree=16,
                )
            )

    notes = [
        f"HIGH_THROUGHPUT_16X1_DP hosts {len(slices)} isolated single-chip TP=4 slices "
        f"({hw.hbm_gib_per_chip:.0f} GiB HBM3e each)."
    ]
    return _finalize_plan(
        plan_id=plan_id,
        preset=PresetKind.HIGH_THROUGHPUT_16X1_DP,
        hw=hw,
        slices=slices,
        notes=notes,
        strict=strict,
    )


def _solve_flex_multi_flagship(
    *,
    hw: HardwareProfile,
    pool_specs: Sequence[tuple[str, PoolRole, ModelMetadata, int, int]],
    transport: PPTransportKind,
    mailbox_buckets: list[StaticMailboxBucket] | None = None,
    min_microbatches: int = 5,
    plan_id: str = "plan-flex-multi-flagship",
    strict: bool = False,
) -> PlacementPlan:
    """Pack arbitrary requested pools (`(pool_id, role, model, chips, dp)`) onto the 4x4 torus."""
    _require_4x4_torus(hw, PresetKind.FLEX_MULTI_FLAGSHIP)

    total_requested = sum(chips for _, _, _, chips, _ in pool_specs)
    if total_requested < 1 or total_requested > hw.chips:
        raise ValueError(
            f"FLEX_MULTI_FLAGSHIP total requested chips ({total_requested}) must be in [1, {hw.chips}]"
        )

    # Sort descending by chip count while preserving input order for ties
    indexed_specs = sorted(
        enumerate(pool_specs),
        key=lambda item: (-item[1][3], item[0]),
    )

    occupied = [[False for _ in range(4)] for _ in range(4)]
    slices_with_order: list[tuple[int, SliceAllocation]] = []

    def _row_free(r: int) -> bool:
        return not any(occupied[r])

    def _half_row_free(r: int, half: int) -> bool:
        cols = (0, 1) if half == 0 else (2, 3)
        return not occupied[r][cols[0]] and not occupied[r][cols[1]]

    def _mark(coords: Sequence[ChipCoord]) -> None:
        for c in coords:
            occupied[c.row][c.col] = True

    def _row_coords(r: int) -> list[ChipCoord]:
        return [ChipCoord(row=r, col=c) for c in range(4)]

    def _half_coords(r: int, half: int) -> list[ChipCoord]:
        cols = (0, 1) if half == 0 else (2, 3)
        return [ChipCoord(row=r, col=cols[0]), ChipCoord(row=r, col=cols[1])]

    for orig_idx, (pool_id, role, model, chips, dp) in indexed_specs:
        if chips == 16:
            if not all(_row_free(r) for r in range(4)):
                raise ValueError(f"Cannot allocate 16 chips for pool '{pool_id}': torus not empty")
            coords = [c for r in range(4) for c in _row_coords(r)]
            _mark(coords)
            slices_with_order.append(
                (
                    orig_idx,
                    _build_slice(
                        slice_id=f"{pool_id}_tp64",
                        pool_id=pool_id,
                        pool_role=role,
                        model=model,
                        stage_chip_groups=(coords,),
                        hw=hw,
                    ),
                )
            )
        elif chips == 12:
            # 3 consecutive full rows -> PP=3 x TP=16 (1-hop South)
            placed = False
            for start_r in (0, 1):
                if all(_row_free(r) for r in range(start_r, start_r + 3)):
                    stage_groups = [_row_coords(r) for r in range(start_r, start_r + 3)]
                    for grp in stage_groups:
                        _mark(grp)
                    slices_with_order.append(
                        (
                            orig_idx,
                            _build_slice(
                                slice_id=f"{pool_id}_pp3_tp16",
                                pool_id=pool_id,
                                pool_role=role,
                                model=model,
                                stage_chip_groups=stage_groups,
                                hw=hw,
                                pp_transport=transport,
                                mailbox_buckets=mailbox_buckets,
                                min_microbatches=max(min_microbatches, 3),
                            ),
                        )
                    )
                    placed = True
                    break
            if not placed:
                raise ValueError(f"No 3 consecutive free rows available for 12-chip pool '{pool_id}'")
        elif chips == 10:
            # Use canonical 10-chip 1-hop Snake on Rows 1-3 (leaving Row 0 and Row 1 East free)
            snake_coords = [c for stage in _CANONICAL_POOL_A_STAGES for c in stage]
            if any(occupied[c.row][c.col] for c in snake_coords):
                raise ValueError(
                    f"Cannot place 10-chip snake pool '{pool_id}': snake coordinates already occupied"
                )
            _mark(snake_coords)
            slices_with_order.append(
                (
                    orig_idx,
                    _build_slice(
                        slice_id=f"{pool_id}_snake_pp5_tp8",
                        pool_id=pool_id,
                        pool_role=role,
                        model=model,
                        stage_chip_groups=_CANONICAL_POOL_A_STAGES,
                        hw=hw,
                        pp_transport=transport,
                        mailbox_buckets=mailbox_buckets,
                        min_microbatches=max(min_microbatches, 5),
                    ),
                )
            )
        elif chips == 8:
            # 2 consecutive aligned rows: prefer (0,1), (2,3), then (1,2)
            placed = False
            for start_r in (0, 2, 1):
                if _row_free(start_r) and _row_free(start_r + 1):
                    coords = _row_coords(start_r) + _row_coords(start_r + 1)
                    _mark(coords)
                    slices_with_order.append(
                        (
                            orig_idx,
                            _build_slice(
                                slice_id=f"{pool_id}_tp32",
                                pool_id=pool_id,
                                pool_role=role,
                                model=model,
                                stage_chip_groups=(coords,),
                                hw=hw,
                            ),
                        )
                    )
                    placed = True
                    break
            if not placed:
                raise ValueError(f"No 2 consecutive free rows available for 8-chip pool '{pool_id}'")
        elif chips == 6:
            # 3 vertically stacked half-rows -> PP=3 x TP=8 (1-hop South)
            placed = False
            for start_r in (0, 1):
                for half in (0, 1):
                    if all(_half_row_free(r, half) for r in range(start_r, start_r + 3)):
                        stage_groups = [_half_coords(r, half) for r in range(start_r, start_r + 3)]
                        for grp in stage_groups:
                            _mark(grp)
                        slices_with_order.append(
                            (
                                orig_idx,
                                _build_slice(
                                    slice_id=f"{pool_id}_pp3_tp8",
                                    pool_id=pool_id,
                                    pool_role=role,
                                    model=model,
                                    stage_chip_groups=stage_groups,
                                    hw=hw,
                                    pp_transport=transport,
                                    mailbox_buckets=mailbox_buckets,
                                    min_microbatches=max(min_microbatches, 3),
                                ),
                            )
                        )
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                raise ValueError(f"No 3-row half-column available for 6-chip pool '{pool_id}'")
        elif chips == 4:
            placed = False
            for r in range(4):
                if _row_free(r):
                    coords = _row_coords(r)
                    _mark(coords)
                    slices_with_order.append(
                        (
                            orig_idx,
                            _build_slice(
                                slice_id=f"{pool_id}_tp16",
                                pool_id=pool_id,
                                pool_role=role,
                                model=model,
                                stage_chip_groups=(coords,),
                                hw=hw,
                            ),
                        )
                    )
                    placed = True
                    break
            if not placed:
                raise ValueError(f"No full free row available for 4-chip pool '{pool_id}'")
        elif chips == 2:
            placed = False
            for r in range(4):
                for half in (0, 1):
                    if _half_row_free(r, half):
                        coords = _half_coords(r, half)
                        _mark(coords)
                        if dp == 2:
                            for dp_idx, chip in enumerate(coords):
                                slices_with_order.append(
                                    (
                                        orig_idx,
                                        _build_slice(
                                            slice_id=f"{pool_id}_dp{dp_idx}_tp4",
                                            pool_id=pool_id,
                                            pool_role=role,
                                            model=model,
                                            stage_chip_groups=((chip,),),
                                            hw=hw,
                                            dp_degree=2,
                                        ),
                                    )
                                )
                        elif dp > 2 and (len(coords) * hw.lncs_per_chip) % dp == 0:
                            eff_tp = (len(coords) * hw.lncs_per_chip) // dp
                            slices_with_order.append(
                                (
                                    orig_idx,
                                    _build_slice(
                                        slice_id=f"{pool_id}_tp{eff_tp}_dp{dp}",
                                        pool_id=pool_id,
                                        pool_role=role,
                                        model=model,
                                        stage_chip_groups=(coords,),
                                        hw=hw,
                                        dp_degree=dp,
                                        tp_degree_override=eff_tp,
                                    ),
                                )
                            )
                        else:
                            slices_with_order.append(
                                (
                                    orig_idx,
                                    _build_slice(
                                        slice_id=f"{pool_id}_tp8",
                                        pool_id=pool_id,
                                        pool_role=role,
                                        model=model,
                                        stage_chip_groups=(coords,),
                                        hw=hw,
                                    ),
                                )
                            )
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                raise ValueError(f"No aligned half-row available for 2-chip pool '{pool_id}'")
        elif chips == 1:
            placed = False
            for r in range(4):
                for c in range(4):
                    if not occupied[r][c]:
                        coord = ChipCoord(row=r, col=c)
                        _mark([coord])
                        slices_with_order.append(
                            (
                                orig_idx,
                                _build_slice(
                                    slice_id=f"{pool_id}_c{coord.chip_id:02d}_tp4",
                                    pool_id=pool_id,
                                    pool_role=role,
                                    model=model,
                                    stage_chip_groups=((coord,),),
                                    hw=hw,
                                ),
                            )
                        )
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                raise ValueError(f"No free chip available for 1-chip pool '{pool_id}'")
        else:
            raise ValueError(
                f"Unsupported chip count {chips} for pool '{pool_id}' in FLEX_MULTI_FLAGSHIP; "
                "supported row/snake-aligned chip counts are {1, 2, 4, 6, 8, 10, 12, 16}."
            )

    slices_with_order.sort(key=lambda item: item[0])
    slices = [slc for _, slc in slices_with_order]
    notes = [
        f"FLEX_MULTI_FLAGSHIP dynamically packed {len(slices)} slice(s) across "
        f"{total_requested}/{hw.chips} chips with row-aligned power-of-2 collectives."
    ]
    return _finalize_plan(
        plan_id=plan_id,
        preset=PresetKind.FLEX_MULTI_FLAGSHIP,
        hw=hw,
        slices=slices,
        notes=notes,
        strict=strict,
    )


def _solve_dev_single_chip(
    *,
    preset: PresetKind,
    hw: HardwareProfile,
    models: Sequence[ModelMetadata],
    pool_id: str = "pool_dev",
    plan_id: str | None = None,
    strict: bool = False,
) -> PlacementPlan:
    if hw.chips != 1:
        raise ValueError(
            f"Preset '{preset.value}' requires a single-chip hardware profile, "
            f"got '{hw.profile_id}' ({hw.chips} chips)"
        )
    if preset == PresetKind.DEV_SINGLE_CHIP_TRN1:
        default_model = get_default_model_metadata("Llama-3.2-3B")
    else:
        default_model = get_default_model_metadata("Qwen4-35B-A3B")
    model = models[0] if models else default_model
    chip0 = ChipCoord(row=0, col=0)

    slc = _build_slice(
        slice_id=f"{pool_id}_tp{hw.total_lncs}",
        pool_id=pool_id,
        pool_role=PoolRole.SHARED_ACCEL_SANDBOX,
        model=model,
        stage_chip_groups=((chip0,),),
        hw=hw,
    )
    notes = [
        f"{preset.value} single-chip dev slice on {hw.instance_type}: "
        f"visible_cores='{slc.visible_cores_env}', TP={slc.tp_degree}, LNC={hw.default_lnc}."
    ]
    return _finalize_plan(
        plan_id=plan_id or f"plan-{preset.value}",
        preset=preset,
        hw=hw,
        slices=[slc],
        notes=notes,
        strict=strict,
    )


def _model_from_pool_config(pool: PoolConfig) -> ModelMetadata:
    base = get_default_model_metadata(pool.model_id, quant_format=pool.quant_format)
    updates: dict[str, object] = {
        "model_id": pool.model_id,
        "quant_format": pool.quant_format,
        "max_position_embeddings": pool.max_seq_len,
    }
    if pool.num_hidden_layers is not None:
        updates["num_hidden_layers"] = pool.num_hidden_layers
    if pool.hidden_size is not None:
        updates["hidden_size"] = pool.hidden_size
    if pool.num_attention_heads is not None:
        updates["num_attention_heads"] = pool.num_attention_heads
    if pool.num_key_value_heads is not None:
        updates["num_key_value_heads"] = pool.num_key_value_heads
    if pool.num_routed_experts is not None:
        updates["num_routed_experts"] = pool.num_routed_experts
    if pool.num_shared_experts is not None:
        updates["num_shared_experts"] = pool.num_shared_experts
    if pool.weights_gib_override is not None:
        updates["weights_gib_override"] = pool.weights_gib_override
    return base.model_copy(update=updates)


def solve_preset(
    preset: PresetKind,
    hw: HardwareProfile | None = None,
    models: list[ModelMetadata] | None = None,
    transport: PPTransportKind = PPTransportKind.POSIX_SHM_STAGE_WORKERS,
    *,
    strict: bool = False,
) -> PlacementPlan:
    """Solve a canonical Topology PlacementPlan for a named PresetKind."""
    resolved_hw = hw if hw is not None else _default_hw_for_preset(preset)
    model_list = list(models) if models is not None else []

    if preset == PresetKind.CANONICAL_10_4_2:
        return _solve_canonical_10_4_2(
            hw=resolved_hw,
            models=model_list,
            transport=transport,
            strict=strict,
        )
    if preset == PresetKind.FLAGSHIP_TP64:
        return _solve_flagship_tp64(hw=resolved_hw, models=model_list, strict=strict)
    if preset == PresetKind.MULTI_MODEL_8_4_4:
        return _solve_multi_model_8_4_4(hw=resolved_hw, models=model_list, strict=strict)
    if preset == PresetKind.HIGH_THROUGHPUT_16X1_DP:
        return _solve_high_throughput_16x1_dp(hw=resolved_hw, models=model_list, strict=strict)
    if preset == PresetKind.FLEX_MULTI_FLAGSHIP:
        if not model_list:
            specs = [
                ("pool_a", PoolRole.FLAGSHIP_REASONING, get_default_model_metadata("DeepSeek-V3"), 8, 1),
                ("pool_b", PoolRole.FLAGSHIP_REASONING, get_default_model_metadata("Amazon-FMR/Ergo"), 8, 1),
            ]
        elif len(model_list) == 1:
            specs = [("pool_a", PoolRole.FLAGSHIP_REASONING, model_list[0], 16, 1)]
        elif len(model_list) == 2:
            specs = [
                ("pool_a", PoolRole.FLAGSHIP_REASONING, model_list[0], 8, 1),
                ("pool_b", PoolRole.FLAGSHIP_REASONING, model_list[1], 8, 1),
            ]
        elif len(model_list) == 3:
            specs = [
                ("pool_a", PoolRole.FLAGSHIP_REASONING, model_list[0], 8, 1),
                ("pool_b", PoolRole.HIGH_THROUGHPUT_WORKHORSE, model_list[1], 4, 1),
                ("pool_c", PoolRole.SHARED_ACCEL_SANDBOX, model_list[2], 4, 1),
            ]
        elif len(model_list) == 4:
            specs = [
                ("pool_a", PoolRole.FLAGSHIP_REASONING, model_list[0], 8, 1),
                ("pool_b", PoolRole.HIGH_THROUGHPUT_WORKHORSE, model_list[1], 4, 1),
                ("pool_c", PoolRole.SHARED_ACCEL_SANDBOX, model_list[2], 2, 1),
                ("pool_d", PoolRole.SHARED_ACCEL_SANDBOX, model_list[3], 2, 1),
            ]
        else:
            if len(model_list) > 16:
                raise ValueError(
                    f"FLEX_MULTI_FLAGSHIP supports at most 16 models, got {len(model_list)}"
                )
            specs = [
                (f"pool_{idx:02d}", PoolRole.CUSTOM, m, 1, 1)
                for idx, m in enumerate(model_list)
            ]
        return _solve_flex_multi_flagship(
            hw=resolved_hw,
            pool_specs=specs,
            transport=transport,
            strict=strict,
        )
    if preset in (PresetKind.DEV_SINGLE_CHIP_TRN1, PresetKind.DEV_SINGLE_CHIP_TRN2):
        return _solve_dev_single_chip(
            preset=preset,
            hw=resolved_hw,
            models=model_list,
            strict=strict,
        )

    raise ValueError(f"Unsupported PresetKind: {preset}")


def solve_stack(
    stack: StackConfig,
    hw: HardwareProfile | None = None,
    *,
    strict: bool = False,
) -> PlacementPlan:
    """Solve a Topology PlacementPlan directly from a validated StackConfig."""
    resolved_hw = hw if hw is not None else load_hardware_profile(stack.hardware.instance_type)
    preset = stack.metadata.preset
    plan_id = f"plan-{stack.metadata.name}"
    pool_models = [_model_from_pool_config(p) for p in stack.pools]

    if preset == PresetKind.CANONICAL_10_4_2:
        # Match pools by chip count (10, 4, 2) if provided, else preserve declaration order
        ordered_pools: list[PoolConfig] = list(stack.pools)
        if len(ordered_pools) == 3 and sorted(p.chips for p in ordered_pools) == [2, 4, 10]:
            p10 = next(p for p in ordered_pools if p.chips == 10)
            p4 = next(p for p in ordered_pools if p.chips == 4)
            p2 = next(p for p in ordered_pools if p.chips == 2)
            ordered_pools = [p10, p4, p2]
        ordered_models = [_model_from_pool_config(p) for p in ordered_pools]
        pid_a = ordered_pools[0].pool_id if len(ordered_pools) >= 1 else "pool_a"
        pid_b = ordered_pools[1].pool_id if len(ordered_pools) >= 2 else "pool_b"
        pid_c = ordered_pools[2].pool_id if len(ordered_pools) >= 3 else "pool_c"
        pool_c_tp = ordered_pools[2].tp if len(ordered_pools) >= 3 else None
        pool_c_dp = ordered_pools[2].dp if len(ordered_pools) >= 3 else 1
        return _solve_canonical_10_4_2(
            hw=resolved_hw,
            models=ordered_models,
            transport=stack.runtime.interstage_transport,
            pool_ids=(pid_a, pid_b, pid_c),
            pool_c_tp=pool_c_tp,
            pool_c_dp=pool_c_dp,
            mailbox_buckets=stack.runtime.nki_comm_mailboxes,
            min_microbatches=stack.runtime.min_microbatches,
            plan_id=plan_id,
            strict=strict,
        )

    if preset == PresetKind.FLAGSHIP_TP64:
        return _solve_flagship_tp64(
            hw=resolved_hw,
            models=pool_models,
            pool_id=stack.pools[0].pool_id,
            plan_id=plan_id,
            strict=strict,
        )

    if preset == PresetKind.MULTI_MODEL_8_4_4:
        ordered_pools = list(stack.pools)
        if len(ordered_pools) == 3 and sorted(p.chips for p in ordered_pools) == [4, 4, 8]:
            p8 = next(p for p in ordered_pools if p.chips == 8)
            p4s = [p for p in ordered_pools if p.chips == 4]
            ordered_pools = [p8, p4s[0], p4s[1]]
        ordered_models = [_model_from_pool_config(p) for p in ordered_pools]
        pid0 = ordered_pools[0].pool_id if len(ordered_pools) >= 1 else "pool_row01"
        pid1 = ordered_pools[1].pool_id if len(ordered_pools) >= 2 else "pool_row2"
        pid2 = ordered_pools[2].pool_id if len(ordered_pools) >= 3 else "pool_row3"
        return _solve_multi_model_8_4_4(
            hw=resolved_hw,
            models=ordered_models,
            pool_ids=(pid0, pid1, pid2),
            plan_id=plan_id,
            strict=strict,
        )

    if preset == PresetKind.HIGH_THROUGHPUT_16X1_DP:
        assignments: list[tuple[str, PoolRole, ModelMetadata]] = []
        for pool, model in zip(stack.pools, pool_models, strict=True):
            count = max(pool.chips, pool.dp) if len(stack.pools) == 1 else pool.chips
            for _ in range(count):
                assignments.append((pool.pool_id, pool.role, model))
        return _solve_high_throughput_16x1_dp(
            hw=resolved_hw,
            models=pool_models,
            pool_assignments=assignments,
            plan_id=plan_id,
            strict=strict,
        )

    if preset == PresetKind.FLEX_MULTI_FLAGSHIP:
        specs = [
            (pool.pool_id, pool.role, model, pool.chips, pool.dp)
            for pool, model in zip(stack.pools, pool_models, strict=True)
        ]
        return _solve_flex_multi_flagship(
            hw=resolved_hw,
            pool_specs=specs,
            transport=stack.runtime.interstage_transport,
            mailbox_buckets=stack.runtime.nki_comm_mailboxes,
            min_microbatches=stack.runtime.min_microbatches,
            plan_id=plan_id,
            strict=strict,
        )

    if preset in (PresetKind.DEV_SINGLE_CHIP_TRN1, PresetKind.DEV_SINGLE_CHIP_TRN2):
        return _solve_dev_single_chip(
            preset=preset,
            hw=resolved_hw,
            models=pool_models,
            pool_id=stack.pools[0].pool_id,
            plan_id=plan_id,
            strict=strict,
        )

    raise ValueError(f"Unsupported PresetKind in StackConfig: {preset}")
