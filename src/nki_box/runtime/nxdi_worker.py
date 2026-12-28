# SPDX-License-Identifier: Apache-2.0
"""Clean AWS NxDI (neuronx-distributed-inference) NeuronConfig builder for custom runtime."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field

from nki_box.contracts.archetype import ModelMetadata
from nki_box.contracts.placement import SliceAllocation

DEFAULT_CONTEXT_BUCKETS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384, 32768)
DEFAULT_DECODE_BUCKETS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384, 32768)


class NxdiNeuronConfig(BaseModel):
    """Typed AWS NxDI `NeuronConfig` specification emitted by NKI Magic Box."""

    runtime_engine: Literal["nxdi_custom"] = "nxdi_custom"
    model_id: str
    slice_id: str
    tp_degree: int = Field(ge=1)
    pp_degree: int = Field(ge=1)
    world_size: int = Field(ge=1)
    logical_nc_config: Literal[1, 2] = 2
    batch_size: int = Field(default=16, ge=1)
    max_context_length: int = Field(default=32768, ge=512)
    seq_len: int = Field(default=32768, ge=512)
    torch_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    kv_cache_dtype: Literal["float8_e4m3fn", "bfloat16"] = "float8_e4m3fn"
    is_block_kv_layout: bool = True
    pa_block_size: int = Field(default=32, ge=16)
    pa_num_blocks: int = Field(ge=16)
    is_prefix_caching: bool = True
    attn_block_tkg_nki_kernel_enabled: bool = True
    enable_bucketing: bool = True
    context_encoding_buckets: list[int]
    token_generation_buckets: list[int]
    flash_decoding_enabled: bool = True
    on_device_sampling: bool = True

    def to_nxdi_kwargs(self) -> dict[str, Any]:
        """Convert to kwargs compatible with `neuronx_distributed_inference.models.config.NeuronConfig`."""
        return {
            "tp_degree": self.tp_degree,
            "pp_degree": self.pp_degree,
            "world_size": self.world_size,
            "logical_nc_config": self.logical_nc_config,
            "batch_size": self.batch_size,
            "max_context_length": self.max_context_length,
            "seq_len": self.seq_len,
            "torch_dtype": self.torch_dtype,
            "kv_cache_dtype": self.kv_cache_dtype,
            "is_block_kv_layout": self.is_block_kv_layout,
            "pa_block_size": self.pa_block_size,
            "pa_num_blocks": self.pa_num_blocks,
            "is_prefix_caching": self.is_prefix_caching,
            "attn_block_tkg_nki_kernel_enabled": self.attn_block_tkg_nki_kernel_enabled,
            "enable_bucketing": self.enable_bucketing,
            "context_encoding_buckets": list(self.context_encoding_buckets),
            "token_generation_buckets": list(self.token_generation_buckets),
            "flash_decoding_enabled": self.flash_decoding_enabled,
            "on_device_sampling": self.on_device_sampling,
        }


def compute_pa_num_blocks(
    *,
    kv_headroom_gib_per_lnc: float,
    num_layers_on_stage: int,
    num_kv_heads: int,
    tp_degree: int,
    head_dim: int,
    pa_block_size: int = 32,
    kv_cache_dtype: Literal["float8_e4m3fn", "bfloat16"] = "float8_e4m3fn",
    hbm_utilization_target: float = 0.85,
) -> int:
    """Compute exact PagedAttention block count fitting inside per-LNC KV HBM headroom."""
    if pa_block_size < 16 or (pa_block_size & (pa_block_size - 1)) != 0:
        raise ValueError(f"pa_block_size must be a power of 2 >= 16, got {pa_block_size}")
    if num_layers_on_stage < 1:
        raise ValueError("num_layers_on_stage must be >= 1.")

    kv_elem_bytes = 1 if kv_cache_dtype == "float8_e4m3fn" else 2
    kv_heads_per_rank = max(1, math.ceil(num_kv_heads / tp_degree))
    # 2 tensors (K + V) * layers_on_stage * kv_heads_per_rank * block_size * head_dim * elem_bytes
    bytes_per_block = (
        2 * num_layers_on_stage * kv_heads_per_rank * pa_block_size * head_dim * kv_elem_bytes
    )
    usable_bytes = max(0.0, kv_headroom_gib_per_lnc) * (1024.0**3) * hbm_utilization_target
    raw_blocks = int(usable_bytes // bytes_per_block)
    # Round down to a multiple of 16 blocks while guaranteeing minimum floor of 16 for sim configs
    aligned = (raw_blocks // 16) * 16
    return max(16, aligned)


def _bounded_buckets(candidates: list[int] | tuple[int, ...], max_len: int) -> list[int]:
    filtered = sorted({b for b in candidates if b <= max_len})
    if not filtered or filtered[-1] != max_len:
        filtered.append(max_len)
    return filtered


def build_nxdi_neuron_config(
    model: ModelMetadata,
    slice_alloc: SliceAllocation,
    *,
    max_batch_size: int = 16,
    max_context_length: int | None = None,
    pa_block_size: int = 32,
    pa_num_blocks: int | None = None,
    context_encoding_buckets: list[int] | None = None,
    token_generation_buckets: list[int] | None = None,
) -> NxdiNeuronConfig:
    """Build a verified custom-runtime `NxdiNeuronConfig` for a placed model slice."""
    effective_max_ctx = (
        min(model.max_position_embeddings, 32768)
        if max_context_length is None
        else max_context_length
    )
    kv_dtype: Literal["float8_e4m3fn", "bfloat16"] = (
        "float8_e4m3fn" if model.kv_cache_dtype == "fp8_e4m3" else "bfloat16"
    )

    if pa_num_blocks is None:
        if slice_alloc.stages:
            min_headroom = min(s.kv_headroom_gib_per_lnc for s in slice_alloc.stages)
            max_stage_layers = max(
                max(1, s.layer_end - s.layer_start) for s in slice_alloc.stages
            )
        else:
            min_headroom = 8.0
            max_stage_layers = math.ceil(model.num_hidden_layers / slice_alloc.pp_degree)
        computed_blocks = compute_pa_num_blocks(
            kv_headroom_gib_per_lnc=min_headroom,
            num_layers_on_stage=max_stage_layers,
            num_kv_heads=model.num_key_value_heads,
            tp_degree=slice_alloc.tp_degree,
            head_dim=model.head_dim,
            pa_block_size=pa_block_size,
            kv_cache_dtype=kv_dtype,
        )
    else:
        computed_blocks = pa_num_blocks

    cte_buckets = _bounded_buckets(
        context_encoding_buckets if context_encoding_buckets is not None else DEFAULT_CONTEXT_BUCKETS,
        effective_max_ctx,
    )
    tkg_buckets = _bounded_buckets(
        token_generation_buckets if token_generation_buckets is not None else DEFAULT_DECODE_BUCKETS,
        effective_max_ctx,
    )

    return NxdiNeuronConfig(
        runtime_engine="nxdi_custom",
        model_id=model.model_id,
        slice_id=slice_alloc.slice_id,
        tp_degree=slice_alloc.tp_degree,
        pp_degree=slice_alloc.pp_degree,
        world_size=slice_alloc.tp_degree * slice_alloc.pp_degree,
        logical_nc_config=slice_alloc.lnc_config,
        batch_size=max_batch_size,
        max_context_length=effective_max_ctx,
        seq_len=effective_max_ctx,
        torch_dtype="bfloat16",
        kv_cache_dtype=kv_dtype,
        is_block_kv_layout=True,
        pa_block_size=pa_block_size,
        pa_num_blocks=computed_blocks,
        is_prefix_caching=True,
        attn_block_tkg_nki_kernel_enabled=True,
        enable_bucketing=True,
        context_encoding_buckets=cte_buckets,
        token_generation_buckets=tkg_buckets,
        flash_decoding_enabled=True,
        on_device_sampling=True,
    )
