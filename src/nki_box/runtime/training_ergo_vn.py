# SPDX-License-Identifier: Apache-2.0
"""Ergo-1.0-VN Training Mesh Generator (2x trn2.48xlarge / 128 LNC / 3.2 Tbps EFAv3) & Young-Daly."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class ErgoTrainingMode(StrEnum):
    QLORA_MXFP4 = "qlora_mxfp4"
    FULL_BF16_FSDP = "full_bf16_fsdp"


class YoungDalySchedule(BaseModel):
    """Optimal checkpoint interval computed via Young (1974) and Daly (2006) equations."""

    checkpoint_time_sec: float = Field(gt=0.0)
    mtbf_sec: float = Field(gt=0.0)
    restart_time_sec: float = Field(ge=0.0)
    tau_young_sec: float = Field(gt=0.0)
    tau_daly_sec: float = Field(gt=0.0)
    optimal_interval_steps: int | None = None
    expected_efficiency: float = Field(ge=0.0, le=1.0)


class ErgoHbmPerLncBreakdown(BaseModel):
    """Deterministic per-LNC HBM3e training memory estimate."""

    weights_gib: float = Field(ge=0.0)
    gradients_gib: float = Field(ge=0.0)
    optimizer_states_gib: float = Field(ge=0.0)
    activations_gib: float = Field(ge=0.0)
    total_gib: float = Field(ge=0.0)
    usable_hbm_gib: float = Field(gt=0.0)
    fits_hbm: bool


class ErgoTrainingMeshConfig(BaseModel):
    """Validated training configuration for Ergo-1.0-VN on 2x trn2.48xlarge (128 LNCs)."""

    run_name: str
    mode: ErgoTrainingMode
    instance_type: Literal["trn2.48xlarge"] = "trn2.48xlarge"
    num_nodes: int = Field(default=2, ge=1)
    chips_per_node: int = 16
    lnc_config: Literal[2] = 2
    lncs_per_node: int = 64
    total_chips: int = Field(ge=16)
    total_lncs: int = Field(ge=64)
    total_hbm_gib: float = Field(gt=0.0)
    efa_gbps_per_node: int = 3200
    efa_interfaces_per_node: int = 16
    tp_degree: int = Field(ge=1)
    pp_degree: int = Field(ge=1)
    dp_fsdp_degree: int = Field(ge=1)
    zero_stage: Literal[1, 2, 3]
    lora_rank: int | None = None
    lora_alpha: int | None = None
    model_params_billions: float = Field(gt=0.0)
    global_batch_size: int = Field(ge=1)
    seq_len: int = Field(ge=512)
    hbm_per_lnc: ErgoHbmPerLncBreakdown
    checkpoint_schedule: YoungDalySchedule
    distributed_env: dict[str, str]


def compute_young_daly_interval(
    checkpoint_time_sec: float,
    mtbf_sec: float,
    *,
    restart_time_sec: float = 0.0,
    step_time_sec: float | None = None,
) -> YoungDalySchedule:
    """Compute Young (1974) & Daly (2006) optimal checkpoint intervals and training efficiency.

    - Young (1974) first-order: `tau_young = sqrt(2 * delta * M)`
    - Daly (2006) higher-order (`delta < 2 * M`):
      `tau_daly = sqrt(2 * delta * M) * (1 + (1/3) * sqrt(delta/(2*M)) + (1/9) * (delta/(2*M))) - delta`
    """
    if checkpoint_time_sec <= 0.0:
        raise ValueError(f"checkpoint_time_sec must be > 0, got {checkpoint_time_sec}")
    if mtbf_sec <= 0.0:
        raise ValueError(f"mtbf_sec must be > 0, got {mtbf_sec}")
    if restart_time_sec < 0.0:
        raise ValueError(f"restart_time_sec must be >= 0, got {restart_time_sec}")

    delta = checkpoint_time_sec
    mtbf = mtbf_sec
    tau_young = math.sqrt(2.0 * delta * mtbf)

    if delta < 2.0 * mtbf:
        ratio = delta / (2.0 * mtbf)
        tau_daly = max(
            1.0,
            tau_young * (1.0 + (1.0 / 3.0) * math.sqrt(ratio) + (1.0 / 9.0) * ratio) - delta,
        )
    else:
        tau_daly = mtbf

    # Expected useful compute fraction under Poisson failures with rate 1 / mtbf
    checkpoint_overhead = delta / (tau_daly + delta)
    rework_and_restart = (0.5 * tau_daly + delta + restart_time_sec) / mtbf
    efficiency = max(0.0, min(1.0, 1.0 - checkpoint_overhead - rework_and_restart))

    opt_steps: int | None = None
    if step_time_sec is not None:
        if step_time_sec <= 0.0:
            raise ValueError(f"step_time_sec must be > 0, got {step_time_sec}")
        opt_steps = max(1, round(tau_daly / step_time_sec))

    return YoungDalySchedule(
        checkpoint_time_sec=delta,
        mtbf_sec=mtbf,
        restart_time_sec=restart_time_sec,
        tau_young_sec=tau_young,
        tau_daly_sec=tau_daly,
        optimal_interval_steps=opt_steps,
        expected_efficiency=efficiency,
    )


def build_ergo_training_config(
    mode: ErgoTrainingMode,
    *,
    run_name: str = "ergo-1.0-vn",
    num_nodes: int = 2,
    model_params_billions: float = 32.0,
    tp_degree: int = 8,
    pp_degree: int = 1,
    lora_rank: int = 64,
    lora_alpha: int = 128,
    global_batch_size: int = 512,
    seq_len: int = 4096,
    checkpoint_write_gib_s: float = 8.0,
    cluster_mtbf_hours: float = 24.0,
    restart_time_sec: float = 90.0,
    step_time_sec: float = 2.5,
) -> ErgoTrainingMeshConfig:
    """Build a verified Ergo-1.0-VN `2x trn2.48xlarge` (`128` LNC / `3.2 Tbps` EFAv3) training plan."""
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be >= 1, got {num_nodes}")
    lncs_per_node = 64
    chips_per_node = 16
    total_lncs = num_nodes * lncs_per_node
    total_chips = num_nodes * chips_per_node
    total_hbm_gib = num_nodes * 1536.0
    usable_hbm_per_lnc = 22.0  # 24.0 GiB/LNC - 2.0 GiB Neuron runtime reserve

    if total_lncs % (tp_degree * pp_degree) != 0:
        raise ValueError(
            f"total_lncs={total_lncs} must be divisible by tp_degree*pp_degree={tp_degree * pp_degree}."
        )
    dp_fsdp = total_lncs // (tp_degree * pp_degree)
    params_total = model_params_billions * 1e9
    gib = 1024.0**3

    if mode == ErgoTrainingMode.QLORA_MXFP4:
        # Base weights quantized to MXFP4 (~0.5625 B/param incl. E8M0 scale) sharded across TP*PP*DP
        base_weight_bytes = params_total * 0.5625 / total_lncs
        # Trainable LoRA adapters (~1.5% of parameter count) in BF16 weights+grads + FP32 AdamW
        lora_params = params_total * 0.015 * (lora_rank / 64.0)
        adapter_weight_bytes = lora_params * 2.0 / total_lncs
        weights_gib = (base_weight_bytes + adapter_weight_bytes) / gib
        gradients_gib = (lora_params * 2.0 / total_lncs) / gib
        # AdamW FP32 master + m + v = 12 bytes/trainable param sharded across DP
        optimizer_gib = (lora_params * 12.0 / total_lncs) / gib
        activations_gib = 3.5
        zero_stage: Literal[1, 2, 3] = 1
        ckpt_size_gib = max(0.5, (lora_params * 16.0) / gib)
        eff_rank: int | None = lora_rank
        eff_alpha: int | None = lora_alpha
    else:
        # Full BF16 FSDP (ZeRO-3): weights (2B), grads (2B), FP32 master+m+v (12B) sharded across all 128 LNCs
        weights_gib = (params_total * 2.0 / total_lncs) / gib
        gradients_gib = (params_total * 2.0 / total_lncs) / gib
        optimizer_gib = (params_total * 12.0 / total_lncs) / gib
        activations_gib = 5.5
        zero_stage = 3
        ckpt_size_gib = (params_total * 16.0) / gib
        eff_rank = None
        eff_alpha = None

    total_per_lnc = weights_gib + gradients_gib + optimizer_gib + activations_gib
    hbm_breakdown = ErgoHbmPerLncBreakdown(
        weights_gib=round(weights_gib, 4),
        gradients_gib=round(gradients_gib, 4),
        optimizer_states_gib=round(optimizer_gib, 4),
        activations_gib=round(activations_gib, 4),
        total_gib=round(total_per_lnc, 4),
        usable_hbm_gib=usable_hbm_per_lnc,
        fits_hbm=total_per_lnc <= usable_hbm_per_lnc,
    )

    ckpt_time_sec = max(1.0, ckpt_size_gib / checkpoint_write_gib_s)
    schedule = compute_young_daly_interval(
        checkpoint_time_sec=ckpt_time_sec,
        mtbf_sec=cluster_mtbf_hours * 3600.0,
        restart_time_sec=restart_time_sec,
        step_time_sec=step_time_sec,
    )

    distributed_env = {
        "NEURON_LOGICAL_NC_CONFIG": "2",
        "NEURON_RT_STOCHASTIC_ROUNDING_EN": "1",
        "FI_PROVIDER": "efa",
        "FI_EFA_USE_DEVICE_RDMA": "1",
        "FI_EFA_FORK_SAFE": "1",
        "OFI_NCCL_PROTOCOL": "RDMA",
        "WORLD_SIZE": str(total_lncs),
        "NKI_BOX_TRAINING_MODE": mode.value,
        "NKI_BOX_EFA_GBPS": "3200",
    }

    return ErgoTrainingMeshConfig(
        run_name=run_name,
        mode=mode,
        num_nodes=num_nodes,
        total_chips=total_chips,
        total_lncs=total_lncs,
        total_hbm_gib=total_hbm_gib,
        tp_degree=tp_degree,
        pp_degree=pp_degree,
        dp_fsdp_degree=dp_fsdp,
        zero_stage=zero_stage,
        lora_rank=eff_rank,
        lora_alpha=eff_alpha,
        model_params_billions=model_params_billions,
        global_batch_size=global_batch_size,
        seq_len=seq_len,
        hbm_per_lnc=hbm_breakdown,
        checkpoint_schedule=schedule,
        distributed_env=distributed_env,
    )
