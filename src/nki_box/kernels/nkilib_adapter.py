# SPDX-License-Identifier: Apache-2.0
"""Clean Apache-2.0 adapter probing official AWS `nkilib` kernels bundled in `neuronx-cc`."""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from typing import Any

from nki_box.contracts.kernel import ExecBackend, FallbackReason
from nki_box.kernels.dispatch import is_nkilib_available


@dataclass(frozen=True, slots=True)
class NkilibKernelSpec:
    """Descriptor for an official `nkilib` kernel entrypoint."""

    name: str
    candidate_modules: tuple[str, ...]
    candidate_symbols: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NkilibProbeResult:
    """Result of probing a single `nkilib` kernel."""

    name: str
    available: bool
    resolved_module: str | None
    resolved_symbol: str | None
    backend: ExecBackend
    fallback_reason: FallbackReason
    detail: str


@dataclass(frozen=True, slots=True)
class NkilibInventory:
    """Aggregated availability inventory across tracked official `nkilib` primitives."""

    nkilib_installed: bool
    kernels: dict[str, NkilibProbeResult]

    @property
    def available_names(self) -> list[str]:
        return sorted(name for name, res in self.kernels.items() if res.available)


OFFICIAL_NKILIB_SPECS: dict[str, NkilibKernelSpec] = {
    "rmsnorm_quant": NkilibKernelSpec(
        name="rmsnorm_quant",
        candidate_modules=(
            "nkilib.core.rmsnorm_quant",
            "nkilib.core.rmsnorm_quant.rmsnorm_quant",
        ),
        candidate_symbols=("rmsnorm_quant_kernel", "rmsnorm_quant"),
    ),
    "quantization": NkilibKernelSpec(
        name="quantization",
        candidate_modules=(
            "nkilib.core.quantization",
            "nkilib.core.quantization.quantize",
        ),
        candidate_symbols=("quantize_mx", "quantize_fp8", "quantize"),
    ),
    "attention_cte": NkilibKernelSpec(
        name="attention_cte",
        candidate_modules=(
            "nkilib.core.attention.attention_cte",
            "nkilib.core.attention_cte",
        ),
        candidate_symbols=("attention_cte", "attention_cte_kernel"),
    ),
    "attention_tkg": NkilibKernelSpec(
        name="attention_tkg",
        candidate_modules=(
            "nkilib.core.attention.attention_tkg",
            "nkilib.core.attention_tkg",
        ),
        candidate_symbols=("attention_tkg", "attention_tkg_kernel"),
    ),
    "bwmm_shard_on_block": NkilibKernelSpec(
        name="bwmm_shard_on_block",
        candidate_modules=(
            "nkilib.core.moe.bwmm_shard_on_block",
            "nkilib.core.bwmm_shard_on_block",
        ),
        candidate_symbols=("bwmm_shard_on_block", "bwmm_shard_on_block_kernel"),
    ),
}


def resolve_nkilib_callable(kernel_name: str) -> tuple[Any | None, NkilibProbeResult]:
    """Attempt to resolve an official `nkilib` kernel callable with structured fallback reporting."""
    if kernel_name not in OFFICIAL_NKILIB_SPECS:
        raise KeyError(
            f"Unknown nkilib kernel '{kernel_name}'. Known: {sorted(OFFICIAL_NKILIB_SPECS)}"
        )

    spec = OFFICIAL_NKILIB_SPECS[kernel_name]
    if not is_nkilib_available():
        return None, NkilibProbeResult(
            name=kernel_name,
            available=False,
            resolved_module=None,
            resolved_symbol=None,
            backend=ExecBackend.FALLBACK_TORCH_NEURON,
            fallback_reason=FallbackReason.NKI_SDK_NOT_INSTALLED,
            detail="nkilib package (bundled with neuronx-cc on Linux x86_64) is not installed.",
        )

    for module_path in spec.candidate_modules:
        try:
            found_spec = importlib.util.find_spec(module_path)
        except ModuleNotFoundError:
            found_spec = None
        if found_spec is None:
            continue
        try:
            mod = importlib.import_module(module_path)
        except Exception as exc:
            return None, NkilibProbeResult(
                name=kernel_name,
                available=False,
                resolved_module=module_path,
                resolved_symbol=None,
                backend=ExecBackend.FALLBACK_TORCH_NEURON,
                fallback_reason=FallbackReason.NKI_COMPILE_ERROR,
                detail=f"Failed to import {module_path}: {exc}",
            )
        for sym in spec.candidate_symbols:
            fn = getattr(mod, sym, None)
            if callable(fn):
                return fn, NkilibProbeResult(
                    name=kernel_name,
                    available=True,
                    resolved_module=module_path,
                    resolved_symbol=sym,
                    backend=ExecBackend.NKI_NKILIB,
                    fallback_reason=FallbackReason.NONE,
                    detail=f"Resolved {module_path}.{sym}.",
                )

    return None, NkilibProbeResult(
        name=kernel_name,
        available=False,
        resolved_module=None,
        resolved_symbol=None,
        backend=ExecBackend.FALLBACK_TORCH_NEURON,
        fallback_reason=FallbackReason.SILICON_UNSUPPORTED,
        detail=(
            f"nkilib is installed but none of {spec.candidate_modules} exposed "
            f"{spec.candidate_symbols}."
        ),
    )


def probe_nkilib_inventory() -> NkilibInventory:
    """Probe all tracked official `nkilib` primitives and report availability."""
    installed = is_nkilib_available()
    results: dict[str, NkilibProbeResult] = {}
    for name in OFFICIAL_NKILIB_SPECS:
        _, probe = resolve_nkilib_callable(name)
        results[name] = probe
    return NkilibInventory(nkilib_installed=installed, kernels=results)
