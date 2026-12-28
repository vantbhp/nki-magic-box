# SPDX-License-Identifier: Apache-2.0
"""Primitive #5b: Zero-Copy Lock-Free POSIX Shared Memory SPSC Ring Buffer for PP Stage Workers."""

from __future__ import annotations

import struct
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np
from numpy.typing import NDArray

RING_MAGIC = 0x4E4B494252494E47  # "NKIBRING"
RING_VERSION = 1
HEADER_BYTES = 64
SLOT_META_BYTES = 128
CACHELINE_BYTES = 64

# Ring header: magic, version, capacity, slot_bytes, write_idx, read_idx, total_pushed, total_popped
_HEADER_STRUCT = struct.Struct("<8Q")
# Slot metadata: microbatch_id, stage_src, stage_dst, valid_tokens, payload_bytes,
#                dtype_code, ndim, dim0, dim1, dim2, timestamp_ns, flags (96B + 32B pad = 128B)
_SLOT_META_STRUCT = struct.Struct("<12Q32x")

_CODE_TO_DTYPE: dict[int, np.dtype[Any]] = {
    1: np.dtype(np.float32),
    2: np.dtype(np.float16),
    3: np.dtype(np.float64),
    4: np.dtype(np.uint8),
    5: np.dtype(np.int32),
    6: np.dtype(np.int64),
    7: np.dtype(np.uint16),
}
_DTYPE_TO_CODE: dict[np.dtype[Any], int] = {dt: code for code, dt in _CODE_TO_DTYPE.items()}

SENTINEL_MICROBATCH_ID = (1 << 64) - 1
MAX_POSIX_SHM_NAME_LEN = 28  # Safe across macOS (31-char limit incl. '/') and Linux (/dev/shm)


def _align_up(value: int, alignment: int = CACHELINE_BYTES) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def generate_shm_name(prefix: str = "nkib") -> str:
    """Generate a short POSIX-compliant SHM segment name safe on both macOS and Linux."""
    clean_prefix = "".join(ch for ch in prefix if ch.isalnum() or ch == "_")[:8] or "nkib"
    return f"{clean_prefix}_{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True, slots=True)
class SlotMetadata:
    """Micro-batch envelope carried in each SPSC ring buffer slot header."""

    microbatch_id: int
    stage_src: int
    stage_dst: int
    valid_tokens: int
    payload_bytes: int
    dtype: np.dtype[Any]
    shape: tuple[int, ...]
    timestamp_ns: int
    flags: int = 0


class PosixShmSpscRing:
    """Zero-copy lock-free Single-Producer Single-Consumer ring buffer over POSIX Shared Memory.

    Producer owns `write_idx` & `total_pushed`; consumer owns `read_idx` & `total_popped`.
    The creator owns `unlink()`; attached workers call `close()` without unlinking.
    """

    def __init__(
        self,
        shm: SharedMemory,
        *,
        capacity: int,
        slot_bytes: int,
        is_owner: bool,
    ) -> None:
        self._shm = shm
        self._name = shm.name
        self._capacity = capacity
        self._mask = capacity - 1
        self._slot_bytes = slot_bytes
        self._slot_stride = SLOT_META_BYTES + slot_bytes
        self._is_owner = is_owner
        self._closed = False
        self._unlinked = False

    @classmethod
    def create(
        cls,
        *,
        capacity: int = 16,
        slot_bytes: int = 1024 * 1024,
        name: str | None = None,
    ) -> PosixShmSpscRing:
        """Create and initialize a new POSIX SHM SPSC ring buffer."""
        if capacity < 2 or (capacity & (capacity - 1)) != 0:
            raise ValueError(f"capacity must be a power of 2 >= 2, got {capacity}")
        if slot_bytes <= 0:
            raise ValueError(f"slot_bytes must be positive, got {slot_bytes}")

        aligned_slot_bytes = _align_up(slot_bytes, CACHELINE_BYTES)
        shm_name = generate_shm_name() if name is None else name
        if len(shm_name) > MAX_POSIX_SHM_NAME_LEN:
            raise ValueError(
                f"SHM name '{shm_name}' ({len(shm_name)} chars) exceeds safe POSIX limit "
                f"{MAX_POSIX_SHM_NAME_LEN}."
            )

        total_size = HEADER_BYTES + capacity * (SLOT_META_BYTES + aligned_slot_bytes)
        shm = SharedMemory(name=shm_name, create=True, size=total_size)
        assert shm.buf is not None
        _HEADER_STRUCT.pack_into(
            shm.buf,
            0,
            RING_MAGIC,
            RING_VERSION,
            capacity,
            aligned_slot_bytes,
            0,
            0,
            0,
            0,
        )
        return cls(shm, capacity=capacity, slot_bytes=aligned_slot_bytes, is_owner=True)

    @classmethod
    def attach(cls, name: str) -> PosixShmSpscRing:
        """Attach to an existing POSIX SHM SPSC ring buffer created by another process."""
        shm = SharedMemory(name=name, create=False)
        assert shm.buf is not None
        magic, version, capacity, slot_bytes, _, _, _, _ = _HEADER_STRUCT.unpack_from(shm.buf, 0)
        if magic != RING_MAGIC or version != RING_VERSION:
            shm.close()
            raise ValueError(
                f"Corrupt or incompatible SHM ring header in '{name}': magic={magic:#x}, version={version}"
            )
        return cls(shm, capacity=capacity, slot_bytes=slot_bytes, is_owner=False)

    @property
    def name(self) -> str:
        return self._name

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def slot_bytes(self) -> int:
        return self._slot_bytes

    def _buf(self) -> memoryview:
        if self._closed or self._shm.buf is None:
            raise RuntimeError(f"PosixShmSpscRing '{self._name}' is closed.")
        return self._shm.buf

    def _read_u64(self, offset: int) -> int:
        return int(struct.unpack_from("<Q", self._buf(), offset)[0])

    def _write_u64(self, offset: int, value: int) -> None:
        struct.pack_into("<Q", self._buf(), offset, value)

    def _slot_offset(self, index: int) -> int:
        return HEADER_BYTES + (index & self._mask) * self._slot_stride

    @property
    def write_idx(self) -> int:
        return self._read_u64(32)

    @property
    def read_idx(self) -> int:
        return self._read_u64(40)

    @property
    def depth(self) -> int:
        return self.write_idx - self.read_idx

    @property
    def total_pushed(self) -> int:
        return self._read_u64(48)

    @property
    def total_popped(self) -> int:
        return self._read_u64(56)

    def try_push_array(
        self,
        array: NDArray[Any],
        *,
        microbatch_id: int,
        stage_src: int,
        stage_dst: int,
        valid_tokens: int,
        flags: int = 0,
    ) -> bool:
        """Attempt non-blocking zero-copy write of `array` into the next ring slot."""
        w_idx = self.write_idx
        r_idx = self.read_idx
        if (w_idx - r_idx) >= self._capacity:
            return False

        arr = np.ascontiguousarray(array)
        if arr.dtype not in _DTYPE_TO_CODE:
            raise TypeError(f"Unsupported SHM ring dtype: {arr.dtype}")
        if arr.ndim > 3:
            raise ValueError(f"SHM ring supports up to 3D tensors, got shape {arr.shape}")
        payload_bytes = arr.nbytes
        if payload_bytes > self._slot_bytes:
            raise ValueError(
                f"Array size ({payload_bytes} B) exceeds slot capacity ({self._slot_bytes} B)."
            )

        slot_off = self._slot_offset(w_idx)
        data_off = slot_off + SLOT_META_BYTES
        buf = self._buf()

        if payload_bytes > 0:
            dst_view = np.frombuffer(buf, dtype=arr.dtype, count=arr.size, offset=data_off)
            np.copyto(dst_view, arr.reshape(-1))
            del dst_view

        dims = list(arr.shape) + [0] * (3 - arr.ndim)
        _SLOT_META_STRUCT.pack_into(
            buf,
            slot_off,
            microbatch_id,
            stage_src,
            stage_dst,
            valid_tokens,
            payload_bytes,
            _DTYPE_TO_CODE[arr.dtype],
            arr.ndim,
            dims[0],
            dims[1],
            dims[2],
            time.monotonic_ns(),
            flags,
        )
        # Publish write index strictly AFTER payload and metadata are written
        self._write_u64(48, self.total_pushed + 1)
        self._write_u64(32, w_idx + 1)
        return True

    def push_array(
        self,
        array: NDArray[Any],
        *,
        microbatch_id: int,
        stage_src: int,
        stage_dst: int,
        valid_tokens: int,
        flags: int = 0,
        timeout_s: float = 10.0,
    ) -> None:
        """Blocking push with short adaptive backoff until a slot opens or timeout expires."""
        deadline = time.monotonic() + timeout_s
        while not self.try_push_array(
            array,
            microbatch_id=microbatch_id,
            stage_src=stage_src,
            stage_dst=stage_dst,
            valid_tokens=valid_tokens,
            flags=flags,
        ):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {timeout_s}s pushing microbatch {microbatch_id} to '{self._name}'."
                )
            time.sleep(0.0001)

    def push_sentinel(self, *, stage_src: int, stage_dst: int, timeout_s: float = 10.0) -> None:
        """Push a zero-payload end-of-stream sentinel frame to stop downstream worker cleanly."""
        empty = np.empty((0,), dtype=np.float32)
        self.push_array(
            empty,
            microbatch_id=SENTINEL_MICROBATCH_ID,
            stage_src=stage_src,
            stage_dst=stage_dst,
            valid_tokens=0,
            flags=1,
            timeout_s=timeout_s,
        )

    def _decode_slot(self, r_idx: int) -> tuple[SlotMetadata, NDArray[Any]]:
        slot_off = self._slot_offset(r_idx)
        data_off = slot_off + SLOT_META_BYTES
        buf = self._buf()
        (
            microbatch_id,
            stage_src,
            stage_dst,
            valid_tokens,
            payload_bytes,
            dtype_code,
            ndim,
            dim0,
            dim1,
            dim2,
            timestamp_ns,
            flags,
        ) = _SLOT_META_STRUCT.unpack_from(buf, slot_off)
        dtype = _CODE_TO_DTYPE[dtype_code]
        shape = tuple([dim0, dim1, dim2][:ndim])
        count = payload_bytes // dtype.itemsize if dtype.itemsize > 0 else 0
        view = np.frombuffer(buf, dtype=dtype, count=count, offset=data_off).reshape(shape)
        meta = SlotMetadata(
            microbatch_id=microbatch_id,
            stage_src=stage_src,
            stage_dst=stage_dst,
            valid_tokens=valid_tokens,
            payload_bytes=payload_bytes,
            dtype=dtype,
            shape=shape,
            timestamp_ns=timestamp_ns,
            flags=flags,
        )
        return meta, view

    @contextmanager
    def pop_zero_copy(
        self, *, timeout_s: float = 10.0
    ) -> Iterator[tuple[SlotMetadata, NDArray[Any]]]:
        """Yield a true zero-copy NumPy view directly into POSIX SHM and release slot on exit."""
        deadline = time.monotonic() + timeout_s
        while True:
            r_idx = self.read_idx
            w_idx = self.write_idx
            if r_idx < w_idx:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {timeout_s}s waiting to pop from ring '{self._name}'."
                )
            time.sleep(0.0001)

        meta, view = self._decode_slot(r_idx)
        try:
            yield meta, view
        finally:
            del view
            self._write_u64(56, self.total_popped + 1)
            self._write_u64(40, r_idx + 1)

    def try_pop_array(self) -> tuple[SlotMetadata, NDArray[Any]] | None:
        """Non-blocking pop returning `(SlotMetadata, copied_array)` or `None` if empty."""
        r_idx = self.read_idx
        if r_idx >= self.write_idx:
            return None
        meta, view = self._decode_slot(r_idx)
        data = view.copy()
        del view
        self._write_u64(56, self.total_popped + 1)
        self._write_u64(40, r_idx + 1)
        return meta, data

    def pop_array(self, *, timeout_s: float = 10.0) -> tuple[SlotMetadata, NDArray[Any]]:
        """Blocking pop returning `(SlotMetadata, array)`."""
        with self.pop_zero_copy(timeout_s=timeout_s) as (meta, view):
            data = view.copy()
            del view
        return meta, data

    def close(self) -> None:
        """Unmap this process's view of the shared memory segment."""
        if not self._closed:
            self._shm.close()
            self._closed = True

    def unlink(self) -> None:
        """Unlink the underlying POSIX shared memory segment (idempotent)."""
        if not self._unlinked:
            with suppress(FileNotFoundError):
                self._shm.unlink()
            self._unlinked = True

    def close_and_unlink(self) -> None:
        """Close local mapping and unlink segment if owned."""
        self.close()
        if self._is_owner:
            self.unlink()

    def __enter__(self) -> PosixShmSpscRing:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close_and_unlink()


def verify_shm_segments_cleaned(names: list[str]) -> list[str]:
    """Return any SHM segment names that still exist (empty list == 0 leaked segments)."""
    leaked: list[str] = []
    for name in names:
        try:
            probe = SharedMemory(name=name, create=False)
        except FileNotFoundError:
            continue
        else:
            probe.close()
            leaked.append(name)
    return leaked
