# SPDX-License-Identifier: Apache-2.0
"""YAML ArchSpec loader and safetensors key remapper with unmapped diff reporting."""

from __future__ import annotations

import importlib
import json
import re
import struct
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from nki_box.contracts.archetype import ArchSpec, QuantSuffixSpec

_SAFETENSORS_DTYPE_MAP: dict[str, Any] = {
    "BOOL": np.bool_,
    "U8": np.uint8,
    "I8": np.int8,
    "I16": np.int16,
    "U16": np.uint16,
    "F16": np.float16,
    "I32": np.int32,
    "U32": np.uint32,
    "F32": np.float32,
    "I64": np.int64,
    "U64": np.uint64,
    "F64": np.float64,
}


def _default_archetypes_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "archetypes"


def list_arch_specs(archetypes_dir: Path | None = None) -> list[str]:
    """List sorted built-in YAML archetype spec IDs available in configs/archetypes/."""
    directory = archetypes_dir if archetypes_dir is not None else _default_archetypes_dir()
    if not directory.exists():
        return []
    return sorted(p.stem for p in directory.glob("*.yaml"))


def load_arch_spec(path_or_id: str | Path) -> ArchSpec:
    """Load and validate an ArchSpec YAML by explicit path, filename stem, or spec `id`."""
    candidate = Path(path_or_id)
    if candidate.is_file():
        raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
        return ArchSpec.model_validate(raw)

    base_dir = _default_archetypes_dir()
    name = str(path_or_id)
    stem_file = base_dir / (name if name.endswith(".yaml") else f"{name}.yaml")
    if stem_file.is_file():
        raw = yaml.safe_load(stem_file.read_text(encoding="utf-8"))
        return ArchSpec.model_validate(raw)

    if base_dir.is_dir():
        for yaml_path in sorted(base_dir.glob("*.yaml")):
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("id") == name:
                return ArchSpec.model_validate(raw)

    raise FileNotFoundError(
        f"Archetype YAML spec not found: '{path_or_id}' (searched {base_dir})"
    )


def match_arch_spec(
    hf_config: Mapping[str, Any],
    archetypes_dir: Path | None = None,
) -> ArchSpec | None:
    """Find the best matching built-in ArchSpec YAML for a HuggingFace config.json."""
    directory = archetypes_dir if archetypes_dir is not None else _default_archetypes_dir()
    if not directory.is_dir():
        return None

    model_type = str(hf_config.get("model_type", "")).lower()
    raw_archs = hf_config.get("architectures")
    archs = [str(a) for a in raw_archs] if isinstance(raw_archs, list) else []

    for yaml_path in sorted(directory.glob("*.yaml")):
        spec = load_arch_spec(yaml_path)
        type_match = bool(model_type) and model_type in {
            t.lower() for t in spec.match_hf.model_types
        }
        arch_re = re.compile(spec.match_hf.architectures_regex)
        arch_match = bool(archs) and any(arch_re.search(a) for a in archs)
        if type_match or (arch_match and spec.match_hf.architectures_regex != ".*"):
            return spec
    return None


def _match_key_variants(
    canonical_base: str,
    raw_base: str,
    raw_key_set: set[str],
    qs: QuantSuffixSpec,
    mapped: dict[str, str],
    consumed: set[str],
) -> None:
    """Match exact, quantized (.weight_packed/.weight_scale), raw (.weight), and .bias keys."""
    if raw_base in raw_key_set:
        mapped[canonical_base] = raw_base
        consumed.add(raw_base)

    # Derive stem when template explicitly ends with fallback_raw (e.g. '.weight')
    stem = (
        raw_base[: -len(qs.fallback_raw)]
        if qs.fallback_raw and raw_base.endswith(qs.fallback_raw)
        else raw_base
    )

    packed_key = f"{stem}{qs.packed}"
    if packed_key in raw_key_set and packed_key not in consumed:
        mapped[f"{canonical_base}.packed"] = packed_key
        consumed.add(packed_key)

    scale_key = f"{stem}{qs.scale}"
    if scale_key in raw_key_set and scale_key not in consumed:
        mapped[f"{canonical_base}.scale"] = scale_key
        consumed.add(scale_key)

    fallback_key = f"{stem}{qs.fallback_raw}"
    if fallback_key in raw_key_set and fallback_key not in consumed:
        mapped[f"{canonical_base}.weight"] = fallback_key
        consumed.add(fallback_key)

    bias_key = f"{stem}.bias"
    if bias_key in raw_key_set and bias_key not in consumed:
        mapped[f"{canonical_base}.bias"] = bias_key
        consumed.add(bias_key)


def map_safetensor_keys(
    spec: ArchSpec,
    raw_keys: Iterable[str],
    num_layers: int,
    num_experts: int = 0,
) -> tuple[dict[str, str], list[str]]:
    """Map raw safetensors keys onto canonical NKI Magic Box tensor slots.

    Returns `(mapped_dict, unmapped_diff_list)` where:
    - `mapped_dict` maps canonical NKI tensor slot names to source safetensor keys.
    - `unmapped_diff_list` contains sorted raw keys that did not match any slot in `spec`.
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if num_experts < 0:
        raise ValueError(f"num_experts must be >= 0, got {num_experts}")

    raw_key_set = set(raw_keys)
    mapped: dict[str, str] = {}
    consumed: set[str] = set()
    w = spec.weights
    qs = w.quant_suffixes

    # 1. Top-level global tensors
    _match_key_variants("embed", w.embed, raw_key_set, qs, mapped, consumed)
    _match_key_variants("final_norm", w.final_norm, raw_key_set, qs, mapped, consumed)
    _match_key_variants("lm_head", w.lm_head, raw_key_set, qs, mapped, consumed)

    # 2. Layer-scoped and @root-scoped tensor templates
    for canonical_name, tmpl_or_list in w.tensors.items():
        templates = [tmpl_or_list] if isinstance(tmpl_or_list, str) else list(tmpl_or_list)
        multi = len(templates) > 1

        for sub_idx, tmpl in enumerate(templates):
            suffix_slot = f"{canonical_name}.{sub_idx}" if multi else canonical_name

            if tmpl.startswith("@root:"):
                raw_root = tmpl[len("@root:") :]
                _match_key_variants(
                    f"global.{suffix_slot}",
                    raw_root,
                    raw_key_set,
                    qs,
                    mapped,
                    consumed,
                )
                continue

            has_explicit_layer = "{i}" in tmpl
            has_expert = "{e}" in tmpl

            for layer_idx in range(num_layers):
                prefix = w.layer_prefix.format(i=layer_idx)
                if has_expert:
                    for exp_idx in range(num_experts):
                        raw_path = (
                            tmpl.format(i=layer_idx, e=exp_idx)
                            if has_explicit_layer
                            else f"{prefix}.{tmpl.format(e=exp_idx)}"
                        )
                        _match_key_variants(
                            f"layers.{layer_idx}.experts.{exp_idx}.{suffix_slot}",
                            raw_path,
                            raw_key_set,
                            qs,
                            mapped,
                            consumed,
                        )
                else:
                    raw_path = (
                        tmpl.format(i=layer_idx)
                        if has_explicit_layer
                        else f"{prefix}.{tmpl}"
                    )
                    _match_key_variants(
                        f"layers.{layer_idx}.{suffix_slot}",
                        raw_path,
                        raw_key_set,
                        qs,
                        mapped,
                        consumed,
                    )

    unmapped = sorted(raw_key_set - consumed)
    return mapped, unmapped


def read_safetensors_file(path: str | Path) -> dict[str, NDArray[Any]]:
    """Read tensors from a Hugging Face `.safetensors` binary file into NumPy arrays.

    Uses `safetensors.numpy.load_file` when installed, and falls back to an exact
    Safetensors binary-format parser (8-byte little-endian header length + JSON metadata
    + contiguous little-endian tensor payloads) when running without optional deps.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {file_path}")

    try:
        st_numpy = importlib.import_module("safetensors.numpy")
        loaded = st_numpy.load_file(str(file_path))
        return {str(k): np.asarray(v) for k, v in loaded.items()}
    except ImportError:
        pass

    raw = file_path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file (too short): {file_path}")
    (header_len,) = struct.unpack("<Q", raw[:8])
    data_start = 8 + header_len
    if data_start > len(raw):
        raise ValueError(f"Corrupt safetensors header length {header_len} in {file_path}")

    header = json.loads(raw[8:data_start].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object: {file_path}")

    tensors: dict[str, NDArray[Any]] = {}
    payload = memoryview(raw)[data_start:]
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid tensor metadata for '{key}' in {file_path}")
        dtype_tag = str(meta["dtype"])
        if dtype_tag not in _SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype '{dtype_tag}' for tensor '{key}'")
        np_dtype = np.dtype(_SAFETENSORS_DTYPE_MAP[dtype_tag]).newbyteorder("<")
        shape = tuple(int(d) for d in meta["shape"])
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        arr = np.frombuffer(payload[start:end], dtype=np_dtype).reshape(shape).copy()
        tensors[str(key)] = arr
    return tensors


def load_safetensors_mapped(
    path: str | Path,
    spec: ArchSpec,
    *,
    num_layers: int,
    num_experts: int = 0,
) -> tuple[dict[str, NDArray[Any]], dict[str, str], list[str]]:
    """Load a `.safetensors` file and remap every tensor onto canonical NKI Magic Box slots.

    Returns `(mapped_tensors, key_map, unmapped_raw_keys)`.
    """
    raw_tensors = read_safetensors_file(path)
    key_map, unmapped = map_safetensor_keys(
        spec,
        raw_tensors.keys(),
        num_layers=num_layers,
        num_experts=num_experts,
    )
    mapped_tensors = {slot: raw_tensors[raw_key] for slot, raw_key in key_map.items()}
    return mapped_tensors, key_map, unmapped
