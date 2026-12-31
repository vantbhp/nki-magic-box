# SPDX-License-Identifier: Apache-2.0
"""RFC 8785 (JCS) Canonical JSON Serializer & Deterministic SHA-256 `.neff` Cache Key Builder."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from nki_box.contracts.archetype import QuantFormat
from nki_box.contracts.hardware import SiliconGen
from nki_box.contracts.kernel import AllocatorMode
from nki_box.contracts.placement import PPTransportKind, StaticMailboxBucket

# Compiler flags that affect diagnostics/output paths only and NEVER change compiled `.neff` IR.
_NON_SEMANTIC_FLAG_PREFIXES: tuple[str, ...] = (
    "--logfile",
    "--log-file",
    "--log-level",
    "--output",
    "--output-dir",
    "--cache_dir",
    "--cache-dir",
    "--profile-dir",
    "--debug-dump",
    "--tmp-dir",
    "--temp-dir",
    "--verbose",
    "--quiet",
)
_NON_SEMANTIC_STANDALONE_FLAGS: frozenset[str] = frozenset(
    {"-v", "-vv", "-vvv", "-q", "--verbose", "--quiet"}
)
_NON_SEMANTIC_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-o",
        "--logfile",
        "--log-file",
        "--log-level",
        "--output",
        "--output-dir",
        "--cache_dir",
        "--cache-dir",
        "--profile-dir",
        "--debug-dump",
        "--tmp-dir",
        "--temp-dir",
    }
)


def _escape_jcs_string(text: str) -> str:
    """Serialize string strictly per RFC 8785 Section 3.2.2.2."""
    out: list[str] = ['"']
    for ch in text:
        code = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif code == 0x08:
            out.append("\\b")
        elif code == 0x0C:
            out.append("\\f")
        elif code == 0x0A:
            out.append("\\n")
        elif code == 0x0D:
            out.append("\\r")
        elif code == 0x09:
            out.append("\\t")
        elif code < 0x20:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _format_jcs_float(value: float) -> str:
    """Serialize IEEE-754 float64 strictly per RFC 8785 Section 3.2.2.3 (ES6 Number.toString)."""
    if not math.isfinite(value):
        raise ValueError(f"RFC 8785 JCS forbids non-finite JSON numbers, got {value!r}")
    if value == 0.0:
        return "0"

    sign = "-" if value < 0.0 else ""
    abs_val = abs(value)
    # Python 3.11+ repr(float) uses David Gay / shortest round-trip IEEE-754 representation.
    rep = repr(abs_val)
    if "e" in rep or "E" in rep:
        mant_str, exp_str = rep.lower().split("e", 1)
        exp = int(exp_str)
    else:
        mant_str = rep
        exp = 0

    if "." in mant_str:
        int_part, frac_part = mant_str.split(".", 1)
        digits = (int_part + frac_part).lstrip("0")
        dec_pos = len(int_part) + exp
        if int_part == "0":
            leading_frac_zeros = len(frac_part) - len(frac_part.lstrip("0"))
            dec_pos = -leading_frac_zeros + exp
    else:
        digits = mant_str.lstrip("0")
        dec_pos = len(mant_str) + exp

    digits = digits.rstrip("0") or "0"
    k = len(digits)
    n = dec_pos  # Value = 0.{digits} * 10^n

    if k <= n <= 21:
        return sign + digits + ("0" * (n - k))
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + ("0" * (-n)) + digits
    # Exponential form: d.dddde+xx or d.dddde-xx (no leading zeros in exponent)
    exp_val = n - 1
    exp_sign = "+" if exp_val >= 0 else "-"
    if k == 1:
        return f"{sign}{digits}e{exp_sign}{abs(exp_val)}"
    return f"{sign}{digits[0]}.{digits[1:]}e{exp_sign}{abs(exp_val)}"


def canonicalize_jcs(obj: Any) -> str:
    """Serialize a JSON-compatible Python structure into an RFC 8785 (JCS) canonical string."""
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, float):
        return _format_jcs_float(obj)
    if isinstance(obj, str):
        return _escape_jcs_string(obj)
    if isinstance(obj, Mapping):
        items: list[tuple[bytes, str, Any]] = []
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"RFC 8785 JCS requires string object keys, got {type(k).__name__}")
            items.append((k.encode("utf-16-be"), k, v))
        items.sort(key=lambda item: item[0])
        parts = [f"{_escape_jcs_string(k)}:{canonicalize_jcs(v)}" for _, k, v in items]
        return "{" + ",".join(parts) + "}"
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(canonicalize_jcs(item) for item in obj) + "]"
    raise TypeError(f"Unsupported type for RFC 8785 JCS serialization: {type(obj).__name__}")


def strip_non_semantic_compiler_flags(flags: Sequence[str]) -> list[str]:
    """Remove logging, path, and verbosity compiler flags that do not alter `.neff` semantics."""
    semantic: list[str] = []
    skip_next = False
    for token in flags:
        if skip_next:
            skip_next = False
            continue
        stripped = token.strip()
        if not stripped:
            continue
        if stripped in _NON_SEMANTIC_STANDALONE_FLAGS:
            continue
        if stripped in _NON_SEMANTIC_VALUE_FLAGS:
            skip_next = True
            continue
        if any(stripped.startswith(f"{prefix}=") for prefix in _NON_SEMANTIC_FLAG_PREFIXES):
            continue
        semantic.append(stripped)
    return sorted(set(semantic))


def _default_mailbox_tiers() -> list[StaticMailboxBucket]:
    return ["1MB", "8MB", "32MB"]


def _detect_neuron_compiler_version(default: str = "2.29.0") -> str:
    """Return installed `neuronx-cc` package version when available, else current Gate-1 baseline."""
    for pkg in ("neuronx-cc", "neuronxcc"):
        try:
            ver = importlib.metadata.version(pkg).strip()
            if ver:
                return ver
        except importlib.metadata.PackageNotFoundError:
            continue
    return default


def _detect_nki_sdk_version(default: str = "0.8.1") -> str:
    """Return installed `nki` package version when available, else current Gate-1 baseline."""
    try:
        ver = importlib.metadata.version("nki").strip()
        if ver:
            return ver
    except importlib.metadata.PackageNotFoundError:
        pass
    return default


class NeffCacheDescriptor(BaseModel):
    """Semantic descriptor uniquely identifying a compiled `.neff` artifact set."""

    model_id: str
    hf_revision: str = "0000000000000000000000000000000000000000"
    silicon: SiliconGen = SiliconGen.TRN2
    lnc_config: Literal[1, 2] = 2
    tp_degree: int = Field(ge=1)
    pp_degree: int = Field(default=1, ge=1)
    stage_id: int = Field(default=0, ge=0)
    quant_format: QuantFormat = QuantFormat.MXFP4
    runtime_engine: Literal["nxdi_custom"] = "nxdi_custom"
    interstage_transport: PPTransportKind = PPTransportKind.POSIX_SHM_STAGE_WORKERS
    mailbox_tiers: list[StaticMailboxBucket] = Field(default_factory=_default_mailbox_tiers)
    allocator_mode: AllocatorMode = AllocatorMode.COLORING
    pa_block_size: int = Field(default=32, ge=16)
    kv_cache_dtype: Literal["float8_e4m3fn", "bfloat16"] = "float8_e4m3fn"
    context_buckets: list[int] = Field(default_factory=lambda: [512, 1024, 2048, 4096, 8192])
    decode_buckets: list[int] = Field(default_factory=lambda: [512, 1024, 2048, 4096, 8192])
    neuron_compiler_version: str = Field(default_factory=_detect_neuron_compiler_version)
    nki_sdk_version: str = Field(default_factory=_detect_nki_sdk_version)
    compiler_flags: list[str] = Field(default_factory=list)

    def semantic_payload(self) -> dict[str, Any]:
        """Return normalized semantic dictionary ready for RFC 8785 JCS hashing."""
        tier_order = {"1MB": 0, "8MB": 1, "32MB": 2}
        norm_tiers = sorted(set(self.mailbox_tiers), key=lambda t: tier_order[t])
        return {
            "allocator_mode": self.allocator_mode.value,
            "compiler_flags": strip_non_semantic_compiler_flags(self.compiler_flags),
            "context_buckets": sorted(set(self.context_buckets)),
            "decode_buckets": sorted(set(self.decode_buckets)),
            "hf_revision": self.hf_revision,
            "interstage_transport": self.interstage_transport.value,
            "kv_cache_dtype": self.kv_cache_dtype,
            "lnc_config": self.lnc_config,
            "mailbox_tiers": norm_tiers,
            "model_id": self.model_id,
            "neuron_compiler_version": self.neuron_compiler_version,
            "nki_sdk_version": self.nki_sdk_version,
            "pa_block_size": self.pa_block_size,
            "pp_degree": self.pp_degree,
            "quant_format": self.quant_format.value,
            "runtime_engine": self.runtime_engine,
            "silicon": self.silicon.value,
            "stage_id": self.stage_id,
            "tp_degree": self.tp_degree,
        }


def build_neff_cache_key(descriptor: NeffCacheDescriptor) -> str:
    """Compute deterministic 64-char SHA-256 `.neff` cache key via RFC 8785 JCS."""
    canonical = canonicalize_jcs(descriptor.semantic_payload())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
