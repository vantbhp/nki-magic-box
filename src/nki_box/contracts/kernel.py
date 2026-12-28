# SPDX-License-Identifier: Apache-2.0
"""NKI Primitive Kernel dispatch, Auto-Fallback, and Execution Audit contracts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class PrimitiveName(StrEnum):
    MXFP4_GEMM_MOE = "mxfp4_gemm_moe"
    FLASH_ATTN_GQA_SPLIT_KV = "flash_attn_gqa_split_kv"
    LINEAR_SSM_DECODE = "linear_ssm_decode"
    FUSED_RMSNORM_QUANT = "fused_rmsnorm_quant"
    NKI_COMM_P2P = "nki_comm_p2p"


class ExecBackend(StrEnum):
    NKI_TRN3_HW_MX = "nki_trn3_hw_mx"
    NKI_TRN2_CUSTOM = "nki_trn2_custom"
    NKI_TRN1_CUSTOM = "nki_trn1_custom"
    NKI_NKILIB = "nki_nkilib"
    NKI_CPU_SIM = "nki_cpu_sim"
    FALLBACK_TORCH_NEURON = "fallback_torch_neuron"
    FALLBACK_XLA = "fallback_xla"


class FallbackReason(StrEnum):
    NONE = "none"
    SILICON_UNSUPPORTED = "silicon_unsupported"
    SHAPE_TILE_UNALIGNED = "shape_tile_unaligned"
    SBUF_BUDGET_EXCEEDED = "sbuf_budget_exceeded"
    EXPERIMENTAL_DISABLED = "experimental_disabled"
    NKI_COMPILE_ERROR = "nki_compile_error"
    USER_FORCED_FALLBACK = "user_forced_fallback"
    NKI_SDK_NOT_INSTALLED = "nki_sdk_not_installed"


class KernelPolicy(StrEnum):
    NKI_FIRST = "nki_first"
    NKI_STRICT = "nki_strict"
    FALLBACK_ONLY = "fallback_only"


class AllocatorMode(StrEnum):
    LINEAR = "linear"
    COLORING = "coloring"
    RING = "ring"
    FAST = "fast"


class DequantMode(StrEnum):
    LUT256_GATHER = "lut256_gather"
    SCALAR_ALU_U32 = "scalar_alu_u32"


class OpExecRecord(BaseModel):
    op_name: str
    primitive: PrimitiveName
    layer_range: tuple[int, int]
    requested_backend: ExecBackend
    actual_backend: ExecBackend
    fallback_reason: FallbackReason = FallbackReason.NONE
    allocator_mode: AllocatorMode = AllocatorMode.COLORING
    detail: str = ""
    strict_violation: bool = False


class KernelAuditReport(BaseModel):
    model_id: str
    silicon: str
    kernel_policy: KernelPolicy
    records: list[OpExecRecord] = Field(default_factory=list)

    @property
    def nki_op_count(self) -> int:
        return sum(
            1
            for r in self.records
            if r.actual_backend
            in (
                ExecBackend.NKI_TRN3_HW_MX,
                ExecBackend.NKI_TRN2_CUSTOM,
                ExecBackend.NKI_TRN1_CUSTOM,
                ExecBackend.NKI_NKILIB,
                ExecBackend.NKI_CPU_SIM,
            )
        )

    @property
    def fallback_op_count(self) -> int:
        return len(self.records) - self.nki_op_count

    @property
    def has_strict_violations(self) -> bool:
        return any(r.strict_violation for r in self.records)
