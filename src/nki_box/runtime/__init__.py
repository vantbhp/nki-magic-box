# SPDX-License-Identifier: Apache-2.0
"""Custom Multi-Stage Runtime (NxDI + POSIX SHM + Host RAM KV Offload + Expert Tiering + Training)."""

from nki_box.runtime.expert_tiering import (
    ExpertTier,
    ExpertTieringManager,
    LayerTierSnapshot,
    TierTransitionPlan,
)
from nki_box.runtime.host_kv_offload import (
    DEFAULT_PREFIX_BLOCK_SIZE,
    ConditionalTableSpec,
    HostConditionalTableOffloader,
    HostKvOffloadStats,
    HostRamKvOffloader,
    KvBlockKey,
    compute_prefix_block_hashes,
)
from nki_box.runtime.nxdi_worker import (
    DEFAULT_CONTEXT_BUCKETS,
    DEFAULT_DECODE_BUCKETS,
    NxdiNeuronConfig,
    build_nxdi_neuron_config,
    compute_pa_num_blocks,
)
from nki_box.runtime.slice_launcher import (
    SliceLaunchSpec,
    StageProcessSpec,
    build_slice_launch_plan,
    build_stage_env,
)
from nki_box.runtime.stage_worker import (
    MultiStageShmPipeline,
    PipelineMicrobatchOutput,
    PipelineRunResult,
    apply_stage_transform,
    reference_stage_pipeline,
)
from nki_box.runtime.training_ergo_vn import (
    ErgoHbmPerLncBreakdown,
    ErgoTrainingMeshConfig,
    ErgoTrainingMode,
    YoungDalySchedule,
    build_ergo_training_config,
    compute_young_daly_interval,
)
from nki_box.runtime.weight_packer import (
    TpMXFP4Shard,
    reconstruct_dequantized_from_tp_shards,
    repack_adjacent_mxfp4_for_tp,
    shard_and_pack_mxfp4_for_tp,
)

__all__ = [
    "ConditionalTableSpec",
    "DEFAULT_CONTEXT_BUCKETS",
    "DEFAULT_DECODE_BUCKETS",
    "DEFAULT_PREFIX_BLOCK_SIZE",
    "ErgoHbmPerLncBreakdown",
    "ErgoTrainingMeshConfig",
    "ErgoTrainingMode",
    "ExpertTier",
    "ExpertTieringManager",
    "HostConditionalTableOffloader",
    "HostKvOffloadStats",
    "HostRamKvOffloader",
    "KvBlockKey",
    "LayerTierSnapshot",
    "MultiStageShmPipeline",
    "NxdiNeuronConfig",
    "PipelineMicrobatchOutput",
    "PipelineRunResult",
    "SliceLaunchSpec",
    "StageProcessSpec",
    "TierTransitionPlan",
    "TpMXFP4Shard",
    "YoungDalySchedule",
    "apply_stage_transform",
    "build_ergo_training_config",
    "build_nxdi_neuron_config",
    "build_slice_launch_plan",
    "build_stage_env",
    "compute_pa_num_blocks",
    "compute_prefix_block_hashes",
    "compute_young_daly_interval",
    "reconstruct_dequantized_from_tp_shards",
    "reference_stage_pipeline",
    "repack_adjacent_mxfp4_for_tp",
    "shard_and_pack_mxfp4_for_tp",
]
