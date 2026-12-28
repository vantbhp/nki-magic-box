# SPDX-License-Identifier: Apache-2.0
"""Content-addressed `.neff` Artifact Manifest & SHA-256 Integrity Verification."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class CacheIntegrityError(RuntimeError):
    """Raised when a hydrated `.neff` artifact or manifest fails SHA-256 verification."""


def compute_bytes_sha256(data: bytes) -> str:
    """Compute lowercase 64-char SHA-256 hex digest of in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute lowercase 64-char SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_sha256_hex(value: str) -> str:
    lowered = value.lower()
    if len(lowered) != 64 or any(ch not in "0123456789abcdef" for ch in lowered):
        raise ValueError(f"Expected 64-char hex SHA-256 digest, got '{value}'")
    return lowered


class ArtifactEntry(BaseModel):
    """Single compiled binary/metadata entry inside a `.neff` cache bundle."""

    relative_path: str = Field(min_length=1)
    sha256: str
    size_bytes: int = Field(ge=0)
    compression: Literal["zstd", "none"] = "none"
    content_type: str = "application/octet-stream"

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, v: str) -> str:
        return _validate_sha256_hex(v)

    @field_validator("relative_path")
    @classmethod
    def _check_safe_relative_path(cls, v: str) -> str:
        p = Path(v)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Unsafe artifact relative_path '{v}' (path traversal forbidden).")
        return v


class NeffManifest(BaseModel):
    """Atomic manifest describing all `.neff` artifacts for one RFC 8785 cache key."""

    schema_version: Literal["1.0"] = "1.0"
    cache_key: str
    created_at_utc: str
    runtime_engine: Literal["nxdi_custom"] = "nxdi_custom"
    silicon: str
    model_id: str
    artifacts: list[ArtifactEntry] = Field(min_length=1)

    @field_validator("cache_key")
    @classmethod
    def _check_cache_key(cls, v: str) -> str:
        return _validate_sha256_hex(v)

    @property
    def total_bytes(self) -> int:
        return sum(a.size_bytes for a in self.artifacts)


def verify_manifest_integrity(manifest: NeffManifest, base_dir: Path) -> list[str]:
    """Verify every artifact listed in `manifest` exists under `base_dir` with matching size & SHA-256."""
    errors: list[str] = []
    for entry in manifest.artifacts:
        target = base_dir / entry.relative_path
        if not target.exists():
            errors.append(f"Missing artifact: {entry.relative_path}")
            continue
        actual_size = target.stat().st_size
        if actual_size != entry.size_bytes:
            errors.append(
                f"Size mismatch for {entry.relative_path}: "
                f"expected {entry.size_bytes} B, found {actual_size} B"
            )
            continue
        actual_sha = compute_file_sha256(target)
        if actual_sha != entry.sha256:
            errors.append(
                f"SHA-256 mismatch for {entry.relative_path}: "
                f"expected {entry.sha256}, computed {actual_sha}"
            )
    return errors


def verify_manifest_or_raise(manifest: NeffManifest, base_dir: Path) -> None:
    """Raise `CacheIntegrityError` if any artifact fails integrity verification."""
    errors = verify_manifest_integrity(manifest, base_dir)
    if errors:
        raise CacheIntegrityError("; ".join(errors))
