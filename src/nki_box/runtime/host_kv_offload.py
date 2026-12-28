# SPDX-License-Identifier: Apache-2.0
"""LRU + Prefix-Hash Host RAM DDR5 L2 KV Cache Offloader with strict memory ceiling & telemetry."""

from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_PREFIX_BLOCK_SIZE = 32


@dataclass(frozen=True, slots=True)
class KvBlockKey:
    """Canonical L2 Host RAM KV cache key scoped by model, layer, and chained prefix hash."""

    model_id: str
    layer_idx: int
    prefix_hash: str


@dataclass(frozen=True, slots=True)
class HostKvOffloadStats:
    """Rule-0 grounded telemetry snapshot (`hit_rate` is `None` until lookups occur)."""

    hits: int
    misses: int
    puts: int
    evictions: int
    rejected_oversize: int
    bytes_used: int
    max_bytes: int
    entry_count: int
    hit_rate: float | None

    @property
    def used_gib(self) -> float:
        return self.bytes_used / (1024.0**3)

    @property
    def max_gib(self) -> float:
        return self.max_bytes / (1024.0**3)


def compute_prefix_block_hashes(
    token_ids: Sequence[int],
    *,
    block_size: int = DEFAULT_PREFIX_BLOCK_SIZE,
    include_partial_tail: bool = False,
) -> list[str]:
    """Compute chained SHA-256 prefix hashes for fixed-size (`pa_block_size=32`) token blocks.

    Block `b` hashes `(prev_block_hash || token_ids[b*block_size : (b+1)*block_size])`,
    guaranteeing two prompts sharing an identical prefix share identical KV block keys.
    """
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    n_tokens = len(token_ids)
    num_full_blocks = n_tokens // block_size
    hashes: list[str] = []
    prev_digest = b"\x00" * 32

    for blk_idx in range(num_full_blocks):
        start = blk_idx * block_size
        chunk = token_ids[start : start + block_size]
        hasher = hashlib.sha256()
        hasher.update(prev_digest)
        hasher.update(struct.pack(f"<{len(chunk)}q", *chunk))
        prev_digest = hasher.digest()
        hashes.append(prev_digest.hex())

    if include_partial_tail and (n_tokens % block_size != 0):
        tail = token_ids[num_full_blocks * block_size :]
        hasher = hashlib.sha256()
        hasher.update(prev_digest)
        hasher.update(b"PARTIAL")
        hasher.update(struct.pack(f"<{len(tail)}q", *tail))
        hashes.append(hasher.hexdigest())

    return hashes


class HostRamKvOffloader:
    """Host RAM DDR5 L2 KV Cache Offloader with chained prefix hashing and strict LRU eviction."""

    def __init__(self, *, max_bytes: int = 512 * (1024**3)) -> None:
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive, got {max_bytes}")
        self._max_bytes = max_bytes
        self._entries: OrderedDict[KvBlockKey, tuple[bytes, tuple[int, ...], str]] = OrderedDict()
        self._bytes_used = 0
        self._hits = 0
        self._misses = 0
        self._puts = 0
        self._evictions = 0
        self._rejected_oversize = 0

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def bytes_used(self) -> int:
        return self._bytes_used

    def put_block(self, key: KvBlockKey, kv_tensor: NDArray[Any]) -> bool:
        """Insert or refresh a KV tensor block in Host RAM, evicting LRU entries as needed."""
        arr = np.ascontiguousarray(kv_tensor)
        raw = arr.tobytes()
        nbytes = len(raw)
        if nbytes > self._max_bytes:
            self._rejected_oversize += 1
            return False

        if key in self._entries:
            old_raw, _, _ = self._entries.pop(key)
            self._bytes_used -= len(old_raw)

        while self._bytes_used + nbytes > self._max_bytes and self._entries:
            _, (evicted_raw, _, _) = self._entries.popitem(last=False)
            self._bytes_used -= len(evicted_raw)
            self._evictions += 1

        self._entries[key] = (raw, arr.shape, arr.dtype.str)
        self._bytes_used += nbytes
        self._puts += 1
        return True

    def get_block(self, key: KvBlockKey) -> NDArray[Any] | None:
        """Lookup a KV block by prefix key; promotes entry to MRU on hit."""
        entry = self._entries.get(key)
        if entry is None:
            self._misses += 1
            return None
        self._entries.move_to_end(key, last=True)
        self._hits += 1
        raw, shape, dtype_str = entry
        return np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(shape).copy()

    def contains(self, key: KvBlockKey) -> bool:
        """Check membership without mutating LRU order or hit/miss telemetry."""
        return key in self._entries

    def lookup_prefix_chain(
        self,
        *,
        model_id: str,
        layer_idx: int,
        token_ids: Sequence[int],
        block_size: int = DEFAULT_PREFIX_BLOCK_SIZE,
    ) -> list[tuple[str, NDArray[Any]]]:
        """Fetch longest contiguous cached KV prefix for `(model_id, layer_idx, token_ids)`."""
        block_hashes = compute_prefix_block_hashes(token_ids, block_size=block_size)
        matched: list[tuple[str, NDArray[Any]]] = []
        for h in block_hashes:
            blk = self.get_block(KvBlockKey(model_id=model_id, layer_idx=layer_idx, prefix_hash=h))
            if blk is None:
                break
            matched.append((h, blk))
        return matched

    def clear(self) -> None:
        """Drop all cached KV entries while preserving cumulative stats."""
        self._entries.clear()
        self._bytes_used = 0

    def stats(self) -> HostKvOffloadStats:
        """Return grounded cache utilization & hit-rate telemetry."""
        lookups = self._hits + self._misses
        hit_rate = (self._hits / lookups) if lookups > 0 else None
        return HostKvOffloadStats(
            hits=self._hits,
            misses=self._misses,
            puts=self._puts,
            evictions=self._evictions,
            rejected_oversize=self._rejected_oversize,
            bytes_used=self._bytes_used,
            max_bytes=self._max_bytes,
            entry_count=len(self._entries),
            hit_rate=hit_rate,
        )


@dataclass(frozen=True, slots=True)
class ConditionalTableSpec:
    """Descriptor for sparse token-lookup tables pinned in Host DDR5 (0 GiB HBM3e).

    Examples from Dec 2026 frontier models:
    - DeepSeek-V4.1-Flash-1214: 196B Engram Conditional Memory (~196 GB FP8 in 2 TB DDR5)
    - Qwen4-35B-A3B: 20.5B Per-Layer N-gram Embedding (PLE ~41 GB BF16 / ~20.5 GB FP8 in DDR5)
    """

    table_name: str
    model_id: str
    num_rows: int
    embedding_dim: int
    dtype_bytes: int = 2
    hbm_bytes_consumed: int = 0

    @property
    def ddr5_footprint_gib(self) -> float:
        return (self.num_rows * self.embedding_dim * self.dtype_bytes) / (1024.0**3)


class HostConditionalTableOffloader:
    """Host DDR5 sparse embedding table offloader (Engram / PLE) consuming 0 GiB HBM3e."""

    def __init__(self, *, max_ddr5_bytes: int = 1024 * (1024**3)) -> None:
        if max_ddr5_bytes <= 0:
            raise ValueError(f"max_ddr5_bytes must be positive, got {max_ddr5_bytes}")
        self._max_ddr5_bytes = max_ddr5_bytes
        self._tables: dict[str, tuple[ConditionalTableSpec, NDArray[np.float32]]] = {}
        self._lookups = 0
        self._rows_fetched = 0

    def register_table(self, spec: ConditionalTableSpec, weights: NDArray[Any]) -> None:
        arr = np.asarray(weights, dtype=np.float32)
        if arr.shape != (spec.num_rows, spec.embedding_dim):
            raise ValueError(
                f"Weight shape {arr.shape} != expected {(spec.num_rows, spec.embedding_dim)}"
            )
        projected = self.bytes_used + arr.nbytes
        if projected > self._max_ddr5_bytes:
            raise MemoryError(
                f"Host DDR5 budget exceeded: {projected} > {self._max_ddr5_bytes} bytes"
            )
        self._tables[spec.table_name] = (spec, np.ascontiguousarray(arr))

    @property
    def bytes_used(self) -> int:
        return sum(arr.nbytes for _, arr in self._tables.values())

    def lookup_tokens(self, table_name: str, token_ids: Sequence[int]) -> NDArray[np.float32]:
        """Deterministic modulo-hashed lookup on Host DDR5 (0 HBM3e traffic)."""
        if table_name not in self._tables:
            raise KeyError(f"Conditional table not registered: {table_name}")
        spec, arr = self._tables[table_name]
        idx = np.asarray([int(tid) % spec.num_rows for tid in token_ids], dtype=np.int64)
        self._lookups += 1
        self._rows_fetched += len(idx)
        return arr[idx].copy()

    def summary(self) -> dict[str, Any]:
        return {
            "tables": list(self._tables.keys()),
            "ddr5_bytes_used": self.bytes_used,
            "hbm_bytes_used": 0,
            "lookups": self._lookups,
            "rows_fetched": self._rows_fetched,
        }
