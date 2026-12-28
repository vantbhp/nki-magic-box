# SPDX-License-Identifier: Apache-2.0
"""S3 `.neff` Cache: RFC 8785 JCS Key Builder, SHA-256 Manifest, and Atomic CAS Hydrator."""

from nki_box.cache.key_builder import (
    NeffCacheDescriptor,
    build_neff_cache_key,
    canonicalize_jcs,
    strip_non_semantic_compiler_flags,
)
from nki_box.cache.manifest import (
    ArtifactEntry,
    CacheIntegrityError,
    NeffManifest,
    compute_bytes_sha256,
    compute_file_sha256,
    verify_manifest_integrity,
    verify_manifest_or_raise,
)
from nki_box.cache.s3_hydrator import (
    MANIFEST_FILENAME,
    Boto3S3ObjectStore,
    HydrationResult,
    InMemoryObjectStore,
    LocalFsObjectStore,
    NeffCacheHydrator,
    ObjectStoreBackend,
)

__all__ = [
    "ArtifactEntry",
    "Boto3S3ObjectStore",
    "CacheIntegrityError",
    "HydrationResult",
    "InMemoryObjectStore",
    "LocalFsObjectStore",
    "MANIFEST_FILENAME",
    "NeffCacheDescriptor",
    "NeffCacheHydrator",
    "NeffManifest",
    "ObjectStoreBackend",
    "build_neff_cache_key",
    "canonicalize_jcs",
    "compute_bytes_sha256",
    "compute_file_sha256",
    "strip_non_semantic_compiler_flags",
    "verify_manifest_integrity",
    "verify_manifest_or_raise",
]
