# SPDX-License-Identifier: Apache-2.0
"""Adaptive Topology Planner for AWS Trainium 4x4 2D Torus and single-chip instances."""

from nki_box.planner.invariants import verify_plan
from nki_box.planner.memory_model import (
    KNOWN_MODELS,
    ModelMemoryBreakdown,
    estimate_kv_bytes_per_token_per_lnc,
    estimate_max_kv_tokens,
    estimate_model_hbm_gib,
    estimate_model_memory_breakdown,
    estimate_pa_block_bytes_per_lnc,
    estimate_pa_num_blocks,
    estimate_stage_weights_gib_per_lnc,
    get_default_model_metadata,
)
from nki_box.planner.mesh_export import (
    build_mesh_export_document,
    export_stack_yaml_to_mesh,
    render_mesh_export_yaml,
)
from nki_box.planner.solver import PlacementVerificationError, solve_preset, solve_stack
from nki_box.planner.stage_partitioner import partition_layers_dp, stage_layer_counts
from nki_box.planner.torus import (
    chip_and_local_from_lnc,
    chip_id_from_coord,
    chips_to_lnc_ids,
    coord_from_chip_id,
    direction_between,
    format_visible_cores,
    is_chip_set_connected,
    lnc_id_for,
    parse_visible_cores,
    torus_distance,
)

__all__ = [
    "KNOWN_MODELS",
    "ModelMemoryBreakdown",
    "PlacementVerificationError",
    "build_mesh_export_document",
    "chip_and_local_from_lnc",
    "chip_id_from_coord",
    "chips_to_lnc_ids",
    "coord_from_chip_id",
    "direction_between",
    "estimate_kv_bytes_per_token_per_lnc",
    "estimate_max_kv_tokens",
    "estimate_model_hbm_gib",
    "estimate_model_memory_breakdown",
    "estimate_pa_block_bytes_per_lnc",
    "estimate_pa_num_blocks",
    "estimate_stage_weights_gib_per_lnc",
    "export_stack_yaml_to_mesh",
    "format_visible_cores",
    "get_default_model_metadata",
    "is_chip_set_connected",
    "lnc_id_for",
    "parse_visible_cores",
    "partition_layers_dp",
    "render_mesh_export_yaml",
    "solve_preset",
    "solve_stack",
    "stage_layer_counts",
    "torus_distance",
    "verify_plan",
]
