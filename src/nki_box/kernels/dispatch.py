# SPDX-License-Identifier: Apache-2.0
"""NKI SDK probing, compiler configuration, and deterministic backend dispatch."""

from __future__ import annotations

import importlib
import importlib.util
import os
from dataclasses import dataclass, field
from typing import Any

from nki_box.contracts.hardware import CapabilityMatrix, SiliconGen
from nki_box.contracts.kernel import (
    AllocatorMode,
    ExecBackend,
    FallbackReason,
    KernelPolicy,
    OpExecRecord,
    PrimitiveName,
)


@dataclass(frozen=True, slots=True)
class CompileConfigSpec:
    """Serializable NKI compiler configuration when nki.compiler is unavailable."""

    allocator_mode: AllocatorMode
    target: SiliconGen
    nki_sdk_available: bool = False
    compiler_flags: tuple[str, ...] = field(default_factory=tuple)


def is_nki_sdk_available() -> bool:
    """Return True iff the official AWS Neuron NKI SDK (`nki`) can be imported."""
    spec = importlib.util.find_spec("nki")
    if spec is None:
        return False
    try:
        nki_mod = importlib.import_module("nki")
        return hasattr(nki_mod, "jit") and hasattr(nki_mod, "simulate")
    except Exception:
        return False


def is_nki_simulator_env_enabled() -> bool:
    """Return True iff `NKI_SIMULATOR` environment variable is explicitly truthy."""
    return os.environ.get("NKI_SIMULATOR", "").strip().lower() in {"1", "true", "yes", "on"}


def is_nki_kernel_instance(kernel_obj: object) -> bool:
    """Return True iff `kernel_obj` is a genuine `@nki.jit` `nki.Kernel` instance."""
    if not is_nki_sdk_available():
        return False
    nki_mod = importlib.import_module("nki")
    kernel_cls = getattr(nki_mod, "Kernel", None)
    return kernel_cls is not None and isinstance(kernel_obj, kernel_cls)


def is_nkilib_available() -> bool:
    """Return True iff Apache-2.0 `nkilib` (bundled in neuronx-cc) is importable."""
    spec = importlib.util.find_spec("nkilib")
    if spec is None:
        return False
    try:
        importlib.import_module("nkilib")
        return True
    except Exception:
        return False


def build_compile_config(
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
    *,
    target: SiliconGen = SiliconGen.TRN2,
) -> Any:
    """Build a real `nki.compiler.CompileConfig` on Linux NKI SDK, or `CompileConfigSpec` otherwise."""
    if is_nki_sdk_available():
        compiler_mod = importlib.import_module("nki.compiler")
        allocation_enum = getattr(compiler_mod, "Allocation", None)
        alloc_mode_enum = getattr(compiler_mod, "AllocationMode", None)
        compile_cfg_cls = getattr(compiler_mod, "CompileConfig", None)
        if allocation_enum is not None and compile_cfg_cls is not None:
            if allocator_mode == AllocatorMode.LINEAR:
                return compile_cfg_cls(allocation=allocation_enum.LINEAR)
            if allocator_mode == AllocatorMode.COLORING:
                return compile_cfg_cls(allocation=allocation_enum.COLORING)
            if allocator_mode == AllocatorMode.RING and alloc_mode_enum is not None:
                return compile_cfg_cls(
                    allocation=allocation_enum.LINEAR,
                    experimental_allocation_mode=alloc_mode_enum.RING,
                )
            if allocator_mode == AllocatorMode.FAST and alloc_mode_enum is not None:
                return compile_cfg_cls(
                    allocation=allocation_enum.LINEAR,
                    experimental_allocation_mode=alloc_mode_enum.FAST,
                )
            return compile_cfg_cls(allocation=allocation_enum.LINEAR)

    flag_map = {
        AllocatorMode.LINEAR: ("--allocation=linear",),
        AllocatorMode.COLORING: ("--allocation=coloring",),
        AllocatorMode.RING: ("--allocation=linear", "--nisa-allocation-mode=ring"),
        AllocatorMode.FAST: ("--allocation=linear", "--nisa-allocation-mode=fast"),
    }
    return CompileConfigSpec(
        allocator_mode=allocator_mode,
        target=target,
        nki_sdk_available=False,
        compiler_flags=(f"--target={target.value}", *flag_map[allocator_mode]),
    )


def _preferred_nki_backend(
    primitive: PrimitiveName,
    capabilities: CapabilityMatrix,
    *,
    prefer_nkilib: bool,
    nkilib_available: bool,
) -> ExecBackend:
    if primitive == PrimitiveName.MXFP4_GEMM_MOE:
        if capabilities.supports_hw_nc_matmul_mx:
            return ExecBackend.NKI_TRN3_HW_MX
        if capabilities.silicon == SiliconGen.TRN2:
            return ExecBackend.NKI_TRN2_CUSTOM
        return ExecBackend.NKI_TRN1_CUSTOM

    if (
        primitive
        in (
            PrimitiveName.FLASH_ATTN_GQA_SPLIT_KV,
            PrimitiveName.FUSED_RMSNORM_QUANT,
        )
        and prefer_nkilib
        and nkilib_available
    ):
        return ExecBackend.NKI_NKILIB

    if capabilities.silicon in (SiliconGen.TRN2, SiliconGen.TRN3):
        return ExecBackend.NKI_TRN2_CUSTOM
    return ExecBackend.NKI_TRN1_CUSTOM


def select_kernel_backend(
    *,
    op_name: str,
    primitive: PrimitiveName,
    capabilities: CapabilityMatrix,
    policy: KernelPolicy = KernelPolicy.NKI_FIRST,
    layer_range: tuple[int, int] = (0, 0),
    allocator_mode: AllocatorMode = AllocatorMode.COLORING,
    shape_aligned: bool = True,
    sbuf_fits: bool = True,
    experimental_enabled: bool = True,
    prefer_nkilib: bool = False,
    requires_nc_n_gather: bool = False,
    nki_sdk_override: bool | None = None,
    nkilib_override: bool | None = None,
) -> OpExecRecord:
    """Deterministically select execution backend and emit an auditable `OpExecRecord`."""
    sdk_ready = is_nki_sdk_available() if nki_sdk_override is None else nki_sdk_override
    nkilib_ready = is_nkilib_available() if nkilib_override is None else nkilib_override

    requested = _preferred_nki_backend(
        primitive,
        capabilities,
        prefer_nkilib=prefer_nkilib,
        nkilib_available=nkilib_ready,
    )

    if policy == KernelPolicy.FALLBACK_ONLY:
        return OpExecRecord(
            op_name=op_name,
            primitive=primitive,
            layer_range=layer_range,
            requested_backend=requested,
            actual_backend=ExecBackend.FALLBACK_TORCH_NEURON,
            fallback_reason=FallbackReason.USER_FORCED_FALLBACK,
            allocator_mode=allocator_mode,
            detail="Kernel policy set to fallback_only.",
            strict_violation=False,
        )

    strict = policy == KernelPolicy.NKI_STRICT

    if primitive == PrimitiveName.LINEAR_SSM_DECODE and not experimental_enabled:
        return OpExecRecord(
            op_name=op_name,
            primitive=primitive,
            layer_range=layer_range,
            requested_backend=requested,
            actual_backend=ExecBackend.FALLBACK_TORCH_NEURON,
            fallback_reason=FallbackReason.EXPERIMENTAL_DISABLED,
            allocator_mode=allocator_mode,
            detail="Linear SSM NKI track requires enable_ssm_experimental=True.",
            strict_violation=strict,
        )

    if primitive == PrimitiveName.LINEAR_SSM_DECODE and not capabilities.supports_dma_transpose:
        return OpExecRecord(
            op_name=op_name,
            primitive=primitive,
            layer_range=layer_range,
            requested_backend=requested,
            actual_backend=ExecBackend.FALLBACK_TORCH_NEURON,
            fallback_reason=FallbackReason.SILICON_UNSUPPORTED,
            allocator_mode=allocator_mode,
            detail=f"{capabilities.silicon.value} lacks nisa.dma_transpose support.",
            strict_violation=strict,
        )

    if requires_nc_n_gather and not capabilities.supports_nc_n_gather:
        return OpExecRecord(
            op_name=op_name,
            primitive=primitive,
            layer_range=layer_range,
            requested_backend=requested,
            actual_backend=ExecBackend.FALLBACK_TORCH_NEURON,
            fallback_reason=FallbackReason.SILICON_UNSUPPORTED,
            allocator_mode=allocator_mode,
            detail=f"{capabilities.silicon.value} lacks GpSimd nisa.nc_n_gather support.",
            strict_violation=strict,
        )

    if not sbuf_fits:
        return OpExecRecord(
            op_name=op_name,
            primitive=primitive,
            layer_range=layer_range,
            requested_backend=requested,
            actual_backend=ExecBackend.FALLBACK_TORCH_NEURON,
            fallback_reason=FallbackReason.SBUF_BUDGET_EXCEEDED,
            allocator_mode=allocator_mode,
            detail=f"Tile footprint exceeds {capabilities.sbuf_mib_per_pnc:.1f} MiB SBUF per PNC.",
            strict_violation=strict,
        )

    if not shape_aligned:
        return OpExecRecord(
            op_name=op_name,
            primitive=primitive,
            layer_range=layer_range,
            requested_backend=requested,
            actual_backend=ExecBackend.FALLBACK_TORCH_NEURON,
            fallback_reason=FallbackReason.SHAPE_TILE_UNALIGNED,
            allocator_mode=allocator_mode,
            detail="Tensor dimensions violate NKI partition/tile alignment constraints.",
            strict_violation=strict,
        )

    if not sdk_ready:
        return OpExecRecord(
            op_name=op_name,
            primitive=primitive,
            layer_range=layer_range,
            requested_backend=requested,
            actual_backend=ExecBackend.FALLBACK_TORCH_NEURON,
            fallback_reason=FallbackReason.NKI_SDK_NOT_INSTALLED,
            allocator_mode=allocator_mode,
            detail="AWS Neuron NKI SDK not installed in this environment.",
            strict_violation=strict,
        )

    return OpExecRecord(
        op_name=op_name,
        primitive=primitive,
        layer_range=layer_range,
        requested_backend=requested,
        actual_backend=requested,
        fallback_reason=FallbackReason.NONE,
        allocator_mode=allocator_mode,
        detail=f"Selected {requested.value} with {allocator_mode.value} allocator.",
        strict_violation=False,
    )
