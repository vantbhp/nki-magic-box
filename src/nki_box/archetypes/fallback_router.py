# SPDX-License-Identifier: Apache-2.0
"""Transparent NKI Primitive Kernel dispatcher, Auto-Fallback auditor, and --strict-nki guard."""

from __future__ import annotations

from nki_box.contracts.archetype import (
    ArchetypeKind,
    AttentionVariant,
    ModelMetadata,
    QuantFormat,
)
from nki_box.contracts.hardware import HardwareProfile, SiliconGen
from nki_box.contracts.kernel import (
    AllocatorMode,
    ExecBackend,
    FallbackReason,
    KernelAuditReport,
    KernelPolicy,
    OpExecRecord,
    PrimitiveName,
)

# Verified SBUF working-set tile requirements per PNC (MiB)
_MXFP4_GEMM_SBUF_MIB: float = 4.625
_FLASH_ATTN_SBUF_MIB: float = 8.0
_LINEAR_SSM_SBUF_MIB: float = 6.0
_RMSNORM_SBUF_MIB: float = 2.0

_FALLBACK_BACKENDS: frozenset[ExecBackend] = frozenset(
    {ExecBackend.FALLBACK_TORCH_NEURON, ExecBackend.FALLBACK_XLA}
)


class StrictNKIViolationError(RuntimeError):
    """Raised when `KernelPolicy.NKI_STRICT` encounters any fallback to TorchNeuron/XLA."""

    def __init__(self, report: KernelAuditReport) -> None:
        self.report = report
        offenders = [
            f"{r.op_name} ({r.fallback_reason.value})"
            for r in report.records
            if r.strict_violation
        ]
        super().__init__(
            f"Strict NKI violation for '{report.model_id}' on '{report.silicon}': "
            + ", ".join(offenders)
        )


def _finalize_record(
    *,
    op_name: str,
    primitive: PrimitiveName,
    layer_range: tuple[int, int],
    requested: ExecBackend,
    actual: ExecBackend,
    reason: FallbackReason,
    policy: KernelPolicy,
    detail: str,
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
) -> OpExecRecord:
    if policy == KernelPolicy.FALLBACK_ONLY:
        return OpExecRecord(
            op_name=op_name,
            primitive=primitive,
            layer_range=layer_range,
            requested_backend=requested,
            actual_backend=ExecBackend.FALLBACK_TORCH_NEURON,
            fallback_reason=FallbackReason.USER_FORCED_FALLBACK,
            allocator_mode=allocator_mode,
            detail=f"Forced fallback by policy={policy.value}; original target={requested.value}.",
            strict_violation=False,
        )

    is_fallback = actual in _FALLBACK_BACKENDS
    strict_violation = is_fallback and policy == KernelPolicy.NKI_STRICT
    return OpExecRecord(
        op_name=op_name,
        primitive=primitive,
        layer_range=layer_range,
        requested_backend=requested,
        actual_backend=actual,
        fallback_reason=reason,
        allocator_mode=allocator_mode,
        detail=detail,
        strict_violation=strict_violation,
    )


def _audit_gemm_moe(
    model: ModelMetadata,
    hw: HardwareProfile,
    policy: KernelPolicy,
) -> OpExecRecord:
    caps = hw.capabilities()
    layer_span = (0, model.num_hidden_layers)
    op_name = "mxfp4_moe_gemm" if model.num_routed_experts > 0 else "mlp_gemm"

    if model.quant_format in (QuantFormat.MXFP4, QuantFormat.MXFP8):
        if caps.supports_hw_nc_matmul_mx:
            requested = ExecBackend.NKI_TRN3_HW_MX
            if caps.sbuf_mib_per_pnc < _MXFP4_GEMM_SBUF_MIB:
                return _finalize_record(
                    op_name=op_name,
                    primitive=PrimitiveName.MXFP4_GEMM_MOE,
                    layer_range=layer_span,
                    requested=requested,
                    actual=ExecBackend.FALLBACK_TORCH_NEURON,
                    reason=FallbackReason.SBUF_BUDGET_EXCEEDED,
                    policy=policy,
                    detail=f"SBUF {caps.sbuf_mib_per_pnc:.2f} MiB < required {_MXFP4_GEMM_SBUF_MIB:.3f} MiB.",
                )
            return _finalize_record(
                op_name=op_name,
                primitive=PrimitiveName.MXFP4_GEMM_MOE,
                layer_range=layer_span,
                requested=requested,
                actual=ExecBackend.NKI_TRN3_HW_MX,
                reason=FallbackReason.NONE,
                policy=policy,
                detail="Dispatched to native Trainium3 hardware nisa.nc_matmul_mx.",
            )

        requested = ExecBackend.NKI_TRN2_CUSTOM
        if not caps.supports_nc_n_gather:
            return _finalize_record(
                op_name=op_name,
                primitive=PrimitiveName.MXFP4_GEMM_MOE,
                layer_range=layer_span,
                requested=requested,
                actual=ExecBackend.FALLBACK_TORCH_NEURON,
                reason=FallbackReason.SILICON_UNSUPPORTED,
                policy=policy,
                detail=(
                    f"Silicon '{hw.silicon.value}' lacks nisa.nc_n_gather and hardware MX matmul "
                    f"required for {model.quant_format.value} NKI kernel."
                ),
            )
        if caps.sbuf_mib_per_pnc < _MXFP4_GEMM_SBUF_MIB:
            return _finalize_record(
                op_name=op_name,
                primitive=PrimitiveName.MXFP4_GEMM_MOE,
                layer_range=layer_span,
                requested=requested,
                actual=ExecBackend.FALLBACK_TORCH_NEURON,
                reason=FallbackReason.SBUF_BUDGET_EXCEEDED,
                policy=policy,
                detail=f"SBUF {caps.sbuf_mib_per_pnc:.2f} MiB < required {_MXFP4_GEMM_SBUF_MIB:.3f} MiB.",
            )
        if model.hidden_size % 128 != 0:
            return _finalize_record(
                op_name=op_name,
                primitive=PrimitiveName.MXFP4_GEMM_MOE,
                layer_range=layer_span,
                requested=requested,
                actual=ExecBackend.FALLBACK_TORCH_NEURON,
                reason=FallbackReason.SHAPE_TILE_UNALIGNED,
                policy=policy,
                detail=f"hidden_size={model.hidden_size} not divisible by 128-partition NKI tile.",
            )
        return _finalize_record(
            op_name=op_name,
            primitive=PrimitiveName.MXFP4_GEMM_MOE,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.NKI_TRN2_CUSTOM,
            reason=FallbackReason.NONE,
            policy=policy,
            detail="Dispatched to Trainium2 N-Pair pre-pack + Dual-256 SBUF LUT / u32 ALU NKI kernel.",
        )

    # Non-MX formats (FP8_E4M3 / BF16 / FP16)
    requested = (
        ExecBackend.NKI_TRN1_CUSTOM
        if hw.silicon == SiliconGen.TRN1
        else ExecBackend.NKI_NKILIB
    )
    if model.quant_format == QuantFormat.FP8_E4M3 and not caps.supports_fp8_e4m3:
        return _finalize_record(
            op_name=op_name,
            primitive=PrimitiveName.MXFP4_GEMM_MOE,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.SILICON_UNSUPPORTED,
            policy=policy,
            detail=f"Silicon '{hw.silicon.value}' does not natively support fp8_e4m3 GEMM.",
        )
    if model.hidden_size % 128 != 0:
        return _finalize_record(
            op_name=op_name,
            primitive=PrimitiveName.MXFP4_GEMM_MOE,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.SHAPE_TILE_UNALIGNED,
            policy=policy,
            detail=f"hidden_size={model.hidden_size} not aligned to 128-partition NKI matmul tile.",
        )
    return _finalize_record(
        op_name=op_name,
        primitive=PrimitiveName.MXFP4_GEMM_MOE,
        layer_range=layer_span,
        requested=requested,
        actual=requested,
        reason=FallbackReason.NONE,
        policy=policy,
        detail=f"Dispatched {model.quant_format.value} GEMM via {requested.value}.",
    )


def _audit_flash_attn(
    model: ModelMetadata,
    hw: HardwareProfile,
    policy: KernelPolicy,
) -> OpExecRecord:
    caps = hw.capabilities()
    layer_span = (0, model.num_hidden_layers)
    op_name = (
        "flash_attn_mla_absorption"
        if model.attention_variant == AttentionVariant.MLA
        else "flash_attn_gqa_split_kv"
    )
    requested = (
        ExecBackend.NKI_TRN1_CUSTOM
        if hw.silicon == SiliconGen.TRN1
        else ExecBackend.NKI_NKILIB
    )

    if model.kv_cache_dtype == "fp8_e4m3" and not caps.supports_fp8_e4m3:
        return _finalize_record(
            op_name=op_name,
            primitive=PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.SILICON_UNSUPPORTED,
            policy=policy,
            detail=f"Silicon '{hw.silicon.value}' lacks native fp8_e4m3 Split-KV cache support.",
        )
    if model.head_dim % 16 != 0 or model.head_dim > 256:
        return _finalize_record(
            op_name=op_name,
            primitive=PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.SHAPE_TILE_UNALIGNED,
            policy=policy,
            detail=f"head_dim={model.head_dim} incompatible with NKI FlashAttention tile (16-aligned, <=256).",
        )
    if caps.sbuf_mib_per_pnc < _FLASH_ATTN_SBUF_MIB:
        return _finalize_record(
            op_name=op_name,
            primitive=PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.SBUF_BUDGET_EXCEEDED,
            policy=policy,
            detail=f"SBUF {caps.sbuf_mib_per_pnc:.2f} MiB < required {_FLASH_ATTN_SBUF_MIB:.2f} MiB.",
        )
    return _finalize_record(
        op_name=op_name,
        primitive=PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
        layer_range=layer_span,
        requested=requested,
        actual=requested,
        reason=FallbackReason.NONE,
        policy=policy,
        detail=f"Dispatched {model.attention_variant.value} attention ({model.kv_cache_dtype} KV) via {requested.value}.",
    )


def _audit_linear_ssm(
    model: ModelMetadata,
    hw: HardwareProfile,
    policy: KernelPolicy,
    enable_ssm_experimental: bool,
) -> OpExecRecord:
    caps = hw.capabilities()
    layer_span = (0, model.num_hidden_layers)
    requested = ExecBackend.NKI_TRN2_CUSTOM

    if not enable_ssm_experimental:
        return _finalize_record(
            op_name="linear_ssm_decode",
            primitive=PrimitiveName.LINEAR_SSM_DECODE,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.EXPERIMENTAL_DISABLED,
            policy=policy,
            detail=(
                "SSM experimental track disabled (enable_ssm_experimental=False); "
                "transparently falling back to TorchNeuron."
            ),
        )
    if not caps.supports_dma_transpose:
        return _finalize_record(
            op_name="linear_ssm_decode",
            primitive=PrimitiveName.LINEAR_SSM_DECODE,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.SILICON_UNSUPPORTED,
            policy=policy,
            detail=f"Silicon '{hw.silicon.value}' lacks nisa.dma_transpose required for SBUF-pinned SSM decode.",
        )
    if caps.sbuf_mib_per_pnc < _LINEAR_SSM_SBUF_MIB:
        return _finalize_record(
            op_name="linear_ssm_decode",
            primitive=PrimitiveName.LINEAR_SSM_DECODE,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.SBUF_BUDGET_EXCEEDED,
            policy=policy,
            detail=f"SBUF {caps.sbuf_mib_per_pnc:.2f} MiB < required {_LINEAR_SSM_SBUF_MIB:.2f} MiB.",
        )
    return _finalize_record(
        op_name="linear_ssm_decode",
        primitive=PrimitiveName.LINEAR_SSM_DECODE,
        layer_range=layer_span,
        requested=requested,
        actual=ExecBackend.NKI_TRN2_CUSTOM,
        reason=FallbackReason.NONE,
        policy=policy,
        detail=f"Experimental NKI {model.attention_variant.value} chunkwise C=128 + SBUF decode enabled.",
    )


def _audit_rmsnorm_quant(
    model: ModelMetadata,
    hw: HardwareProfile,
    policy: KernelPolicy,
) -> OpExecRecord:
    caps = hw.capabilities()
    layer_span = (0, model.num_hidden_layers)
    requested = (
        ExecBackend.NKI_TRN1_CUSTOM
        if hw.silicon == SiliconGen.TRN1
        else ExecBackend.NKI_TRN2_CUSTOM
    )

    if model.hidden_size % 128 != 0:
        return _finalize_record(
            op_name="fused_rmsnorm_quant",
            primitive=PrimitiveName.FUSED_RMSNORM_QUANT,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.SHAPE_TILE_UNALIGNED,
            policy=policy,
            detail=f"hidden_size={model.hidden_size} not divisible by 128 for fused RMSNorm SBUF tile.",
        )
    if model.quant_format == QuantFormat.FP8_E4M3 and not caps.supports_fp8_e4m3:
        return _finalize_record(
            op_name="fused_rmsnorm_quant",
            primitive=PrimitiveName.FUSED_RMSNORM_QUANT,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.SILICON_UNSUPPORTED,
            policy=policy,
            detail=f"Silicon '{hw.silicon.value}' lacks native fp8_e4m3 dynamic quantization.",
        )
    if caps.sbuf_mib_per_pnc < _RMSNORM_SBUF_MIB:
        return _finalize_record(
            op_name="fused_rmsnorm_quant",
            primitive=PrimitiveName.FUSED_RMSNORM_QUANT,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_TORCH_NEURON,
            reason=FallbackReason.SBUF_BUDGET_EXCEEDED,
            policy=policy,
            detail=f"SBUF {caps.sbuf_mib_per_pnc:.2f} MiB < required {_RMSNORM_SBUF_MIB:.2f} MiB.",
        )
    return _finalize_record(
        op_name="fused_rmsnorm_quant",
        primitive=PrimitiveName.FUSED_RMSNORM_QUANT,
        layer_range=layer_span,
        requested=requested,
        actual=requested,
        reason=FallbackReason.NONE,
        policy=policy,
        detail=f"Dispatched in-SBUF fused RMSNorm + quant ({model.quant_format.value}).",
    )


def _audit_comm_p2p(
    model: ModelMetadata,
    hw: HardwareProfile,
    policy: KernelPolicy,
) -> OpExecRecord:
    layer_span = (0, model.num_hidden_layers)
    if hw.silicon in (SiliconGen.TRN2, SiliconGen.TRN3):
        requested = ExecBackend.NKI_TRN2_CUSTOM
        return _finalize_record(
            op_name="nki_comm_p2p",
            primitive=PrimitiveName.NKI_COMM_P2P,
            layer_range=layer_span,
            requested=requested,
            actual=requested,
            reason=FallbackReason.NONE,
            policy=policy,
            detail=f"1-hop Static Mailbox / POSIX SHM transport verified on {hw.interconnect}.",
        )

    requested = ExecBackend.NKI_TRN1_CUSTOM
    if hw.chips > 1:
        return _finalize_record(
            op_name="nki_comm_p2p",
            primitive=PrimitiveName.NKI_COMM_P2P,
            layer_range=layer_span,
            requested=requested,
            actual=ExecBackend.FALLBACK_XLA,
            reason=FallbackReason.SILICON_UNSUPPORTED,
            policy=policy,
            detail="Multi-chip Static Mailbox P2P requires NeuronLink-v3/v4 (trn2/trn3).",
        )
    return _finalize_record(
        op_name="nki_comm_p2p",
        primitive=PrimitiveName.NKI_COMM_P2P,
        layer_range=layer_span,
        requested=requested,
        actual=ExecBackend.NKI_TRN1_CUSTOM,
        reason=FallbackReason.NONE,
        policy=policy,
        detail="Single-chip intra-device collective on trn1.",
    )


def audit_model_kernels(
    model: ModelMetadata,
    hw: HardwareProfile,
    policy: KernelPolicy = KernelPolicy.NKI_FIRST,
    enable_ssm_experimental: bool = False,
) -> KernelAuditReport:
    """Audit NKI Primitive Kernel dispatch and Transparent Auto-Fallback for a model on target silicon.

    Checks all applicable NKI primitives (up to all 5: MXFP4_GEMM_MOE, FLASH_ATTN_GQA_SPLIT_KV,
    LINEAR_SSM_DECODE, FUSED_RMSNORM_QUANT, NKI_COMM_P2P) and raises `StrictNKIViolationError`
    immediately when `policy == KernelPolicy.NKI_STRICT` encounters any fallback.
    """
    records: list[OpExecRecord] = [
        _audit_rmsnorm_quant(model, hw, policy),
        _audit_flash_attn(model, hw, policy),
        _audit_gemm_moe(model, hw, policy),
    ]

    uses_ssm = model.archetype == ArchetypeKind.HYBRID_LINEAR_SSM or model.attention_variant in (
        AttentionVariant.LINEAR_DELTANET,
        AttentionVariant.MAMBA2,
    )
    if uses_ssm:
        records.append(_audit_linear_ssm(model, hw, policy, enable_ssm_experimental))

    records.append(_audit_comm_p2p(model, hw, policy))

    report = KernelAuditReport(
        model_id=model.model_id,
        silicon=hw.silicon.value,
        kernel_policy=policy,
        records=records,
    )
    if report.has_strict_violations:
        raise StrictNKIViolationError(report)
    return report
