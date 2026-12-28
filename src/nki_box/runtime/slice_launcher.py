# SPDX-License-Identifier: Apache-2.0
"""Per-slice & per-stage Neuron Runtime environment builder (`NEURON_RT_VISIBLE_CORES`, etc.)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from nki_box.contracts.placement import PPTransportKind, SliceAllocation, StagePlacement


class StageProcessSpec(BaseModel):
    """Launch environment and core isolation metadata for a single PP stage worker process."""

    slice_id: str
    pool_id: str
    stage_id: int = Field(ge=0)
    visible_cores_env: str
    lnc_ids: list[int]
    layer_start: int = Field(ge=0)
    layer_end: int = Field(ge=0)
    env: dict[str, str]


class SliceLaunchSpec(BaseModel):
    """Complete multi-stage launch plan for an allocated model slice."""

    slice_id: str
    pool_id: str
    model_id: str
    tp_degree: int = Field(ge=1)
    pp_degree: int = Field(ge=1)
    pp_transport: PPTransportKind
    min_microbatches: int = Field(ge=1)
    stages: list[StageProcessSpec]


def build_stage_env(
    slice_alloc: SliceAllocation,
    stage: StagePlacement,
    *,
    compile_cache_url: str,
    shm_dir: str = "/dev/shm/nki-box",
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build deterministic Neuron Runtime environment variables isolating a PP stage process."""
    env: dict[str, str] = {
        "NEURON_RT_VISIBLE_CORES": stage.visible_cores_env,
        "NEURON_LOGICAL_NC_CONFIG": str(slice_alloc.lnc_config),
        "NEURON_COMPILE_CACHE_URL": compile_cache_url,
        "NEURON_RT_NUM_CORES": str(len(stage.lnc_ids)),
        "NKI_BOX_RUNTIME_ENGINE": "nxdi_custom",
        "NKI_BOX_SLICE_ID": slice_alloc.slice_id,
        "NKI_BOX_POOL_ID": slice_alloc.pool_id,
        "NKI_BOX_MODEL_ID": slice_alloc.model_id,
        "NKI_BOX_STAGE_ID": str(stage.stage_id),
        "NKI_BOX_TP_DEGREE": str(slice_alloc.tp_degree),
        "NKI_BOX_PP_DEGREE": str(slice_alloc.pp_degree),
        "NKI_BOX_PP_TRANSPORT": slice_alloc.pp_transport.value,
        "NKI_BOX_SHM_DIR": shm_dir,
        "NKI_BOX_MAILBOX_BUCKETS": ",".join(slice_alloc.mailbox_buckets),
        "NKI_BOX_MIN_MICROBATCHES": str(slice_alloc.min_microbatches),
    }
    if extra_env:
        env.update(extra_env)
    return env


def build_slice_launch_plan(
    slice_alloc: SliceAllocation,
    *,
    compile_cache_url: str,
    shm_dir: str = "/dev/shm/nki-box",
    extra_env: dict[str, str] | None = None,
) -> SliceLaunchSpec:
    """Build per-stage `StageProcessSpec` entries for every stage in `slice_alloc`."""
    stage_specs = [
        StageProcessSpec(
            slice_id=slice_alloc.slice_id,
            pool_id=slice_alloc.pool_id,
            stage_id=stage.stage_id,
            visible_cores_env=stage.visible_cores_env,
            lnc_ids=list(stage.lnc_ids),
            layer_start=stage.layer_start,
            layer_end=stage.layer_end,
            env=build_stage_env(
                slice_alloc,
                stage,
                compile_cache_url=compile_cache_url,
                shm_dir=shm_dir,
                extra_env=extra_env,
            ),
        )
        for stage in slice_alloc.stages
    ]
    return SliceLaunchSpec(
        slice_id=slice_alloc.slice_id,
        pool_id=slice_alloc.pool_id,
        model_id=slice_alloc.model_id,
        tp_degree=slice_alloc.tp_degree,
        pp_degree=slice_alloc.pp_degree,
        pp_transport=slice_alloc.pp_transport,
        min_microbatches=slice_alloc.min_microbatches,
        stages=stage_specs,
    )
