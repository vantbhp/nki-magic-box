# SPDX-License-Identifier: Apache-2.0
"""Atomic S3 `.neff` Cache Hydrator with Local CAS, `If-None-Match: *`, and SHA-256 Verification."""

from __future__ import annotations

import base64
import hashlib
import importlib
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from nki_box.cache.key_builder import NeffCacheDescriptor, build_neff_cache_key
from nki_box.cache.manifest import (
    ArtifactEntry,
    CacheIntegrityError,
    NeffManifest,
    compute_bytes_sha256,
    compute_file_sha256,
    verify_manifest_integrity,
)

MANIFEST_FILENAME = "manifest.json"


def _sha256_base64(data: bytes) -> str:
    return base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")


class ObjectStoreBackend(Protocol):
    """Pluggable object storage interface supporting Gate 1 local/memory stores and Gate 2 AWS S3."""

    def get_object(self, key: str) -> bytes:
        """Fetch raw object bytes or raise `FileNotFoundError` if absent."""
        ...

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        sha256_b64: str,
        if_none_match: bool = False,
    ) -> bool:
        """Upload object with SHA-256 checksum. Returns False if `if_none_match` hit an existing key."""
        ...

    def exists(self, key: str) -> bool:
        """Return True iff `key` exists in remote object storage."""
        ...


class InMemoryObjectStore:
    """Deterministic in-memory S3-semantics object store for Gate 1 unit tests."""

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}
        self.put_headers_log: list[dict[str, Any]] = []

    def get_object(self, key: str) -> bytes:
        if key not in self._objects:
            raise FileNotFoundError(f"Object not found in memory store: {key}")
        return self._objects[key]

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        sha256_b64: str,
        if_none_match: bool = False,
    ) -> bool:
        actual_b64 = _sha256_base64(data)
        if actual_b64 != sha256_b64:
            raise CacheIntegrityError(
                f"Upload ChecksumSHA256 mismatch for '{key}': expected {sha256_b64}, got {actual_b64}"
            )
        self.put_headers_log.append(
            {
                "key": key,
                "ChecksumAlgorithm": "SHA256",
                "ChecksumSHA256": sha256_b64,
                "IfNoneMatch": "*" if if_none_match else None,
            }
        )
        if if_none_match and key in self._objects:
            return False
        self._objects[key] = bytes(data)
        return True

    def exists(self, key: str) -> bool:
        return key in self._objects

    def corrupt_object_for_test(self, key: str, bad_bytes: bytes) -> None:
        """Simulate silent remote corruption after upload for integrity testing."""
        self._objects[key] = bytes(bad_bytes)


class LocalFsObjectStore:
    """POSIX filesystem-backed S3-compatible store enforcing atomic `If-None-Match: *` via `O_EXCL`."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        rel = Path(key.lstrip("/"))
        if ".." in rel.parts:
            raise ValueError(f"Unsafe object key '{key}'")
        return self.root_dir / rel

    def get_object(self, key: str) -> bytes:
        path = self._resolve(key)
        if not path.exists():
            raise FileNotFoundError(f"Object not found in local store: {key}")
        return path.read_bytes()

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        sha256_b64: str,
        if_none_match: bool = False,
    ) -> bool:
        if _sha256_base64(data) != sha256_b64:
            raise CacheIntegrityError(f"Upload ChecksumSHA256 mismatch for '{key}'.")
        dest = self._resolve(key)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if if_none_match:
            try:
                fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                return False
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception:
                dest.unlink(missing_ok=True)
                raise
            return True

        _atomic_write_bytes(dest, data)
        return True

    def exists(self, key: str) -> bool:
        return self._resolve(key).exists()


class Boto3S3ObjectStore:
    """Production AWS S3 backend using `ChecksumAlgorithm='SHA256'` and `IfNoneMatch='*'`."""

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str = "",
        region: str = "us-east-2",
        s3_client: Any | None = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.region = region
        if s3_client is not None:
            self._client = s3_client
        else:
            boto3 = importlib.import_module("boto3")
            self._client = boto3.client("s3", region_name=region)

    def _full_key(self, key: str) -> str:
        clean = key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def get_object(self, key: str) -> bytes:
        full_key = self._full_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=full_key)
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code in ("NoSuchKey", "404"):
                raise FileNotFoundError(f"s3://{self.bucket}/{full_key}") from exc
            raise
        body: bytes = resp["Body"].read()
        return body

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        sha256_b64: str,
        if_none_match: bool = False,
    ) -> bool:
        full_key = self._full_key(key)
        kwargs: dict[str, Any] = {
            "Bucket": self.bucket,
            "Key": full_key,
            "Body": data,
            "ChecksumAlgorithm": "SHA256",
            "ChecksumSHA256": sha256_b64,
        }
        if if_none_match:
            kwargs["IfNoneMatch"] = "*"
        try:
            self._client.put_object(**kwargs)
            return True
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if if_none_match and code in ("PreconditionFailed", "412"):
                return False
            raise

    def exists(self, key: str) -> bool:
        full_key = self._full_key(key)
        try:
            self._client.head_object(Bucket=self.bucket, Key=full_key)
            return True
        except Exception:
            return False


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Write bytes to a sibling temp file, `fsync()`, then atomically `os.replace()` into place."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class HydrationResult:
    """Measured result of hydrating a `.neff` bundle from local CAS or remote object storage."""

    cache_key: str
    cache_hit: bool
    source: Literal["local_cas", "remote_s3", "miss"]
    local_dir: Path | None
    manifest: NeffManifest | None
    bytes_transferred: int
    elapsed_ms: float
    measured_mib_s: float | None


class NeffCacheHydrator:
    """Content-addressed `.neff` cache hydrator with atomic `tmp -> fsync -> os.replace` commits."""

    def __init__(
        self,
        *,
        local_cache_dir: Path,
        backend: ObjectStoreBackend,
        remote_prefix: str = "neff-cas/v1",
        verify_sha256: bool = True,
    ) -> None:
        self.local_cache_dir = local_cache_dir.resolve()
        self.local_cache_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.remote_prefix = remote_prefix.strip("/")
        self.verify_sha256 = verify_sha256

    def _remote_key(self, cache_key: str, relative_path: str) -> str:
        return f"{self.remote_prefix}/{cache_key}/{relative_path.lstrip('/')}"

    def _local_entry_dir(self, cache_key: str) -> Path:
        return self.local_cache_dir / cache_key

    def publish(
        self,
        descriptor: NeffCacheDescriptor,
        artifact_files: dict[str, Path],
        *,
        compression: Literal["zstd", "none"] = "none",
    ) -> tuple[NeffManifest, dict[str, bool]]:
        """Upload compiled `.neff` files and atomic manifest to remote store (`If-None-Match: *`)."""
        if not artifact_files:
            raise ValueError("artifact_files mapping must not be empty.")
        cache_key = build_neff_cache_key(descriptor)
        entries: list[ArtifactEntry] = []
        uploaded_status: dict[str, bool] = {}

        for rel_path in sorted(artifact_files):
            src_path = artifact_files[rel_path]
            raw = src_path.read_bytes()
            sha_hex = compute_file_sha256(src_path)
            entry = ArtifactEntry(
                relative_path=rel_path,
                sha256=sha_hex,
                size_bytes=len(raw),
                compression=compression,
            )
            entries.append(entry)
            created = self.backend.put_object(
                self._remote_key(cache_key, rel_path),
                raw,
                sha256_b64=_sha256_base64(raw),
                if_none_match=True,
            )
            uploaded_status[rel_path] = created

        manifest = NeffManifest(
            cache_key=cache_key,
            created_at_utc=datetime.now(UTC).isoformat(),
            runtime_engine=descriptor.runtime_engine,
            silicon=descriptor.silicon.value,
            model_id=descriptor.model_id,
            artifacts=entries,
        )
        manifest_bytes = manifest.model_dump_json(indent=2).encode("utf-8")
        manifest_created = self.backend.put_object(
            self._remote_key(cache_key, MANIFEST_FILENAME),
            manifest_bytes,
            sha256_b64=_sha256_base64(manifest_bytes),
            if_none_match=True,
        )
        uploaded_status[MANIFEST_FILENAME] = manifest_created
        return manifest, uploaded_status

    def hydrate(self, descriptor: NeffCacheDescriptor) -> HydrationResult:
        """Hydrate `.neff` bundle into local CAS with atomic commit and strict SHA-256 checks."""
        t0 = time.perf_counter()
        cache_key = build_neff_cache_key(descriptor)
        entry_dir = self._local_entry_dir(cache_key)
        manifest_path = entry_dir / MANIFEST_FILENAME

        # 1. Check local CAS first
        if manifest_path.exists():
            local_manifest = NeffManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
            if local_manifest.cache_key != cache_key:
                raise CacheIntegrityError(
                    f"Local manifest cache_key {local_manifest.cache_key} != expected {cache_key}"
                )
            if not self.verify_sha256 or not verify_manifest_integrity(local_manifest, entry_dir):
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return HydrationResult(
                    cache_key=cache_key,
                    cache_hit=True,
                    source="local_cas",
                    local_dir=entry_dir,
                    manifest=local_manifest,
                    bytes_transferred=0,
                    elapsed_ms=elapsed_ms,
                    measured_mib_s=None,
                )
            # Local CAS entry was corrupted on disk -> remove and refuse silent use
            raise CacheIntegrityError(
                f"Local CAS entry '{cache_key}' failed SHA-256 verification."
            )

        # 2. Fetch manifest from remote object store
        remote_manifest_key = self._remote_key(cache_key, MANIFEST_FILENAME)
        try:
            manifest_bytes = self.backend.get_object(remote_manifest_key)
        except FileNotFoundError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return HydrationResult(
                cache_key=cache_key,
                cache_hit=False,
                source="miss",
                local_dir=None,
                manifest=None,
                bytes_transferred=0,
                elapsed_ms=elapsed_ms,
                measured_mib_s=None,
            )

        manifest = NeffManifest.model_validate_json(manifest_bytes.decode("utf-8"))
        if manifest.cache_key != cache_key:
            raise CacheIntegrityError(
                f"Remote manifest cache_key {manifest.cache_key} != expected {cache_key}"
            )

        # 3. Stage all artifacts inside a unique temp staging dir; verify SHA-256 BEFORE commit
        staging_dir = (
            self.local_cache_dir / f".stage.{cache_key[:12]}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        )
        staging_dir.mkdir(parents=True, exist_ok=True)
        total_bytes = len(manifest_bytes)
        try:
            for artifact in manifest.artifacts:
                raw = self.backend.get_object(
                    self._remote_key(cache_key, artifact.relative_path)
                )
                total_bytes += len(raw)
                if len(raw) != artifact.size_bytes:
                    raise CacheIntegrityError(
                        f"Corrupted remote artifact '{artifact.relative_path}': "
                        f"expected {artifact.size_bytes} B, received {len(raw)} B"
                    )
                if self.verify_sha256:
                    actual_sha = compute_bytes_sha256(raw)
                    if actual_sha != artifact.sha256:
                        raise CacheIntegrityError(
                            f"Corrupted remote artifact '{artifact.relative_path}': "
                            f"expected SHA-256 {artifact.sha256}, got {actual_sha}"
                        )
                _atomic_write_bytes(staging_dir / artifact.relative_path, raw)

            # Atomically move verified files into target CAS directory, then commit manifest last
            entry_dir.mkdir(parents=True, exist_ok=True)
            for artifact in manifest.artifacts:
                dest_file = entry_dir / artifact.relative_path
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging_dir / artifact.relative_path, dest_file)
            _atomic_write_bytes(manifest_path, manifest_bytes)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            if not manifest_path.exists():
                shutil.rmtree(entry_dir, ignore_errors=True)
            raise
        else:
            shutil.rmtree(staging_dir, ignore_errors=True)

        elapsed_sec = time.perf_counter() - t0
        elapsed_ms = elapsed_sec * 1000.0
        mib_s = (total_bytes / (1024.0 * 1024.0)) / elapsed_sec if elapsed_sec > 0.0 else None

        return HydrationResult(
            cache_key=cache_key,
            cache_hit=True,
            source="remote_s3",
            local_dir=entry_dir,
            manifest=manifest,
            bytes_transferred=total_bytes,
            elapsed_ms=elapsed_ms,
            measured_mib_s=mib_s,
        )
