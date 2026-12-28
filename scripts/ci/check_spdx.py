#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify every source, script, infra, and workflow file carries the Apache-2.0 SPDX header."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SPDX_MARKER = "SPDX-License-Identifier: Apache-2.0"

DEFAULT_SCAN_ROOTS = (
    "src",
    "control_plane",
    "dashboard/src",
    "scripts",
    "tests",
    "infra",
    ".github/workflows",
)

SUPPORTED_EXTENSIONS = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".mjs",
        ".cjs",
        ".css",
        ".sh",
        ".tf",
        ".yml",
        ".yaml",
        ".service",
        ".timer",
        ".html",
    }
)

SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "node_modules",
        "dist",
        "build",
        ".terraform",
        ".wrangler",
    }
)


def iter_candidate_files(repo_root: Path, roots: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    for rel_root in roots:
        base = repo_root / rel_root
        if not base.exists():
            continue
        if base.is_file():
            if base.suffix in SUPPORTED_EXTENSIONS:
                found.append(base)
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if any(part in SKIP_DIR_NAMES for part in path.parts):
                continue
            if path.suffix in SUPPORTED_EXTENSIONS:
                found.append(path)
    return found


def has_valid_spdx_header(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            head_lines = [fh.readline() for _ in range(3)]
    except OSError:
        return False
    return any(SPDX_MARKER in line for line in head_lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Apache-2.0 SPDX headers across repository.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    candidates = iter_candidate_files(repo_root, DEFAULT_SCAN_ROOTS)
    missing: list[Path] = [p for p in candidates if not has_valid_spdx_header(p)]

    print(
        f"[check_spdx] scanned={len(candidates)} missing={len(missing)} "
        f"marker='{SPDX_MARKER}'"
    )
    if missing:
        for path in missing:
            rel = path.relative_to(repo_root)
            print(f"  MISSING SPDX: {rel}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
