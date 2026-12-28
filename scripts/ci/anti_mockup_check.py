#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anti-mockup, anti-stub, anti-slop, and test-skip hygiene scanner."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Built dynamically so this checker file itself stays clean under self-scans.
_MARKER_TODO = "TO" + "DO"
_MARKER_FIXME = "FIX" + "ME"
_SLOP_CYAN = "#00F" + "0FF"

CODE_SCAN_ROOTS = ("src", "control_plane/src", "dashboard/src")
TEST_SCAN_ROOTS = ("tests",)

CODE_EXTENSIONS = frozenset({".py", ".ts", ".tsx", ".js", ".mjs", ".css"})

SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        "dist",
        "build",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
    }
)

RE_TODO_FIXME = re.compile(rf"\b(?:{_MARKER_TODO}|{_MARKER_FIXME})\b")
RE_NOT_IMPLEMENTED = re.compile(r"\bNotImplementedError\b")
RE_SLOP_CYAN = re.compile(re.escape(_SLOP_CYAN), re.IGNORECASE)
RE_UNCONDITIONAL_SKIP = re.compile(r"@\s*pytest\.mark\.skip\s*(?:\(|$)")
RE_HARDWARE_MARKERS = re.compile(
    r"pytest\.mark\.(?:gate2_trn2|nki_sdk|gate3_p2p|gate3_chaos)"
)


def scan_code_tree(repo_root: Path) -> tuple[int, list[str]]:
    scanned = 0
    violations: list[str] = []
    for rel_root in CODE_SCAN_ROOTS:
        base = repo_root / rel_root
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in CODE_EXTENSIONS:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            scanned += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            rel = path.relative_to(repo_root)
            for line_no, line in enumerate(text.splitlines(), start=1):
                if RE_TODO_FIXME.search(line):
                    violations.append(f"{rel}:{line_no}: forbidden placeholder marker")
                if RE_NOT_IMPLEMENTED.search(line):
                    violations.append(f"{rel}:{line_no}: forbidden NotImplementedError stub")
                if RE_SLOP_CYAN.search(line):
                    violations.append(f"{rel}:{line_no}: forbidden neon-cyan hex token")
    return scanned, violations


def scan_test_tree(repo_root: Path) -> tuple[int, list[str]]:
    scanned = 0
    violations: list[str] = []
    for rel_root in TEST_SCAN_ROOTS:
        base = repo_root / rel_root
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            scanned += 1
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            rel = path.relative_to(repo_root)
            for idx, line in enumerate(lines):
                line_no = idx + 1
                if RE_TODO_FIXME.search(line):
                    violations.append(f"{rel}:{line_no}: forbidden placeholder marker in test")
                if RE_UNCONDITIONAL_SKIP.search(line):
                    # Allow unconditional skip ONLY if adjacent decorator block has a hardware marker
                    window = "\n".join(lines[max(0, idx - 3) : min(len(lines), idx + 4)])
                    if not RE_HARDWARE_MARKERS.search(window):
                        violations.append(
                            f"{rel}:{line_no}: unconditional @pytest.mark.skip without hardware marker"
                        )
    return scanned, violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan repository for stubs, slop hex, and bad skips.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    code_count, code_violations = scan_code_tree(repo_root)
    test_count, test_violations = scan_test_tree(repo_root)
    all_violations = code_violations + test_violations

    print(
        f"[anti_mockup_check] code_files_scanned={code_count} "
        f"test_files_scanned={test_count} violations={len(all_violations)}"
    )
    if all_violations:
        for item in all_violations:
            print(f"  VIOLATION: {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
