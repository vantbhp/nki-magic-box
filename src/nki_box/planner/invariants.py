# SPDX-License-Identifier: Apache-2.0
"""Formal verifier for the 5 Adaptive Topology Planner invariants (I1-I4 + HBM_fit)."""

from __future__ import annotations

from nki_box.contracts.hardware import HardwareProfile
from nki_box.contracts.placement import PlacementPlan
from nki_box.planner.torus import (
    direction_between,
    format_visible_cores,
    is_chip_set_connected,
    torus_distance,
)

VALID_POW2_TP_SIZES: frozenset[int] = frozenset({1, 2, 4, 8, 16, 32, 64})
RATIO_EPSILON: float = 1e-6
HBM_CONSISTENCY_EPSILON: float = 1e-3


def _check_i1_pow2_groups(plan: PlacementPlan) -> bool:
    if not plan.slices:
        return False
    for slc in plan.slices:
        if slc.tp_degree not in VALID_POW2_TP_SIZES:
            return False
        if len(slc.stages) != slc.pp_degree:
            return False
        for stage in slc.stages:
            group = stage.tp_replica_group
            if len(group) not in VALID_POW2_TP_SIZES:
                return False
            if len(group) != slc.tp_degree:
                return False
            if len(set(group)) != len(group):
                return False
            stage_lnc_set = set(stage.lnc_ids)
            if not set(group).issubset(stage_lnc_set):
                return False
            if len(stage_lnc_set) != slc.tp_degree and (
                len(stage_lnc_set) != slc.tp_degree * slc.dp_degree
            ):
                return False
    return True


def _check_i2_torus_strides(plan: PlacementPlan, hw: HardwareProfile) -> bool:
    if not plan.slices:
        return False
    legal_strides = set(hw.legal_lnc_strides)
    for slc in plan.slices:
        for stage in slc.stages:
            if not stage.chips or not stage.lnc_ids:
                return False
            # Verify all chip coordinates are in bounds for this hardware profile
            stage_chip_ids: set[int] = set()
            for chip in stage.chips:
                if not (0 <= chip.row < hw.torus_rows and 0 <= chip.col < hw.torus_cols):
                    return False
                stage_chip_ids.add(chip.chip_id)

            # Verify LNC IDs belong strictly to the stage's chips and cover every stage chip
            chips_with_lncs: set[int] = set()
            lncs_by_chip: dict[int, list[int]] = {}
            for lnc in stage.lnc_ids:
                if not (0 <= lnc < hw.total_lncs):
                    return False
                cid = lnc // hw.lncs_per_chip
                if cid not in stage_chip_ids:
                    return False
                chips_with_lncs.add(cid)
                lncs_by_chip.setdefault(cid, []).append(lnc)
            if chips_with_lncs != stage_chip_ids:
                return False

            # Verify intra-chip LNC strides are legal
            for chip_lncs in lncs_by_chip.values():
                ordered = sorted(chip_lncs)
                for a, b in zip(ordered, ordered[1:], strict=False):
                    if (b - a) not in legal_strides:
                        return False

            # Verify contiguous NEURON_RT_VISIBLE_CORES
            sorted_lncs = sorted(stage.lnc_ids)
            if sorted_lncs != list(range(sorted_lncs[0], sorted_lncs[-1] + 1)):
                return False
            expected_env = format_visible_cores(sorted_lncs)
            if stage.visible_cores_env != expected_env or "," in stage.visible_cores_env:
                return False

            # Verify intra-stage chip set is connected on the torus with legal LNC strides
            if not is_chip_set_connected(
                stage.chips,
                rows=hw.torus_rows,
                cols=hw.torus_cols,
                allowed_lnc_strides=legal_strides,
                lncs_per_chip=hw.lncs_per_chip,
            ):
                return False
    return True


def _check_i3_disjoint(plan: PlacementPlan, hw: HardwareProfile) -> bool:
    if plan.total_chips != hw.chips or plan.total_lncs != hw.total_lncs:
        return False

    seen_lncs: set[int] = set()
    seen_chips: set[int] = set()
    total_share_ratio = 0.0

    for slc in plan.slices:
        slice_lncs: set[int] = set()
        slice_chips: set[int] = set()
        for stage in slc.stages:
            stage_lncs = set(stage.lnc_ids)
            if len(stage_lncs) != len(stage.lnc_ids):
                return False
            if stage_lncs & seen_lncs:
                return False
            seen_lncs.update(stage_lncs)
            slice_lncs.update(stage_lncs)

            stage_chips = {c.chip_id for c in stage.chips}
            if len(stage_chips) != len(stage.chips):
                return False
            if stage_chips & seen_chips:
                return False
            seen_chips.update(stage_chips)
            slice_chips.update(stage_chips)

        expected_ratio = len(slice_lncs) / float(hw.total_lncs)
        if abs(slc.lnc_share_ratio - expected_ratio) > RATIO_EPSILON:
            return False
        total_share_ratio += slc.lnc_share_ratio

    free_chip_ids = {c.chip_id for c in plan.free_chips}
    if len(free_chip_ids) != len(plan.free_chips):
        return False
    if free_chip_ids & seen_chips:
        return False
    if len(seen_chips) + len(free_chip_ids) != hw.chips:
        return False

    expected_unallocated = (hw.total_lncs - len(seen_lncs)) / float(hw.total_lncs)
    if abs(plan.unallocated_lnc_ratio - expected_unallocated) > RATIO_EPSILON:
        return False
    return abs(total_share_ratio + plan.unallocated_lnc_ratio - 1.0) <= RATIO_EPSILON


def _check_i4_1hop_p2p(plan: PlacementPlan, hw: HardwareProfile) -> bool:
    chip_to_slice: dict[int, str] = {}
    for slc in plan.slices:
        for stage in slc.stages:
            for chip in stage.chips:
                chip_to_slice[chip.chip_id] = slc.slice_id

    for slc in plan.slices:
        num_stages = len(slc.stages)
        for idx, stage in enumerate(slc.stages):
            is_last = idx == num_stages - 1
            if is_last:
                if stage.outbound_p2p:
                    return False
                continue

            if len(stage.outbound_p2p) != slc.tp_degree:
                return False

            next_stage = slc.stages[idx + 1]
            src_lnc_set = set(stage.lnc_ids)
            dst_lnc_set = set(next_stage.lnc_ids)
            seen_src_lncs: set[int] = set()
            seen_dst_lncs: set[int] = set()

            for link in stage.outbound_p2p:
                if link.torus_hops != 1:
                    return False
                if not (
                    0 <= link.src_chip.row < hw.torus_rows
                    and 0 <= link.src_chip.col < hw.torus_cols
                    and 0 <= link.dst_chip.row < hw.torus_rows
                    and 0 <= link.dst_chip.col < hw.torus_cols
                ):
                    return False
                if (
                    torus_distance(
                        link.src_chip,
                        link.dst_chip,
                        rows=hw.torus_rows,
                        cols=hw.torus_cols,
                    )
                    != 1
                ):
                    return False
                try:
                    expected_dir = direction_between(
                        link.src_chip,
                        link.dst_chip,
                        rows=hw.torus_rows,
                        cols=hw.torus_cols,
                    )
                except ValueError:
                    return False
                if link.direction != expected_dir:
                    return False

                if link.src_lnc // hw.lncs_per_chip != link.src_chip.chip_id:
                    return False
                if link.dst_lnc // hw.lncs_per_chip != link.dst_chip.chip_id:
                    return False

                # Neither endpoint may belong to another slice, and 1-hop means zero intermediate chips
                if chip_to_slice.get(link.src_chip.chip_id) != slc.slice_id:
                    return False
                if chip_to_slice.get(link.dst_chip.chip_id) != slc.slice_id:
                    return False

                if link.src_lnc not in src_lnc_set or link.dst_lnc not in dst_lnc_set:
                    return False
                if link.src_lnc in seen_src_lncs or link.dst_lnc in seen_dst_lncs:
                    return False
                seen_src_lncs.add(link.src_lnc)
                seen_dst_lncs.add(link.dst_lnc)

    return True


def _check_hbm_fit(plan: PlacementPlan, hw: HardwareProfile) -> bool:
    if not plan.slices:
        return False
    for slc in plan.slices:
        for stage in slc.stages:
            if stage.kv_headroom_gib_per_lnc <= 0.0:
                return False
            if stage.weights_gib_per_lnc + hw.runtime_reserve_gib_per_lnc >= hw.hbm_gib_per_lnc:
                return False
            max_possible_headroom = hw.usable_hbm_gib_per_lnc - stage.weights_gib_per_lnc
            if stage.kv_headroom_gib_per_lnc > max_possible_headroom + HBM_CONSISTENCY_EPSILON:
                return False
    return True


def verify_plan(plan: PlacementPlan, hw: HardwareProfile) -> dict[str, bool]:
    """Verify all 5 formal topology and HBM invariants on a PlacementPlan."""
    return {
        "I1_pow2_groups": _check_i1_pow2_groups(plan),
        "I2_torus_strides": _check_i2_torus_strides(plan, hw),
        "I3_disjoint": _check_i3_disjoint(plan, hw),
        "I4_1hop_p2p": _check_i4_1hop_p2p(plan, hw),
        "HBM_fit": _check_hbm_fit(plan, hw),
    }
