#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Clean-room boundary & Apache-2.0 provenance checker for NKI Magic Box."""

from __future__ import annotations

import argparse
import ast
import hashlib
import re
import sys
from pathlib import Path

FORBIDDEN_VLLM_PATTERNS = (
    re.compile(r"\bvllm[-_]neuron\b", re.IGNORECASE),
)

FORBIDDEN_UPSTREAM_COPY_PATTERNS = (
    re.compile(r"\bCovex-Code\b", re.IGNORECASE),
    re.compile(r"\bcovex[-_]neuron\b", re.IGNORECASE),
    re.compile(r"Copyright.*Covex", re.IGNORECASE),
    re.compile(r"Copyright.*vLLM", re.IGNORECASE),
    re.compile(r"pip\s+install.*vllm[-_]neuron", re.IGNORECASE),
)

FORBIDDEN_IMPORT_PREFIXES = ("vllm_neuron", "vllm", "covex_neuron", "covex")

NEGATIVE_DOCTOR_CHECK_ALLOWLIST = re.compile(
    r"(?:_is_vllm_neuron_installed|find_spec\(\s*['\"]vllm_neuron['\"]\s*\)|"
    r"for\s+pkg_name\s+in\s*\(\s*['\"]vllm-neuron['\"]|zero\s+`?vllm-neuron`?\s+check)",
    re.IGNORECASE,
)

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


def check_license_and_notice(repo_root: Path) -> list[str]:
    errors: list[str] = []
    license_path = repo_root / "LICENSE"
    notice_path = repo_root / "NOTICE"

    if not license_path.is_file():
        errors.append("Missing root LICENSE file.")
    else:
        text = license_path.read_text(encoding="utf-8", errors="replace")
        required_fragments = (
            "Apache License",
            "Version 2.0, January 2004",
            "http://www.apache.org/licenses/",
            "END OF TERMS AND CONDITIONS",
        )
        for frag in required_fragments:
            if frag not in text:
                errors.append(f"LICENSE missing required Apache-2.0 text: '{frag}'")
        digest = hashlib.sha256(license_path.read_bytes()).hexdigest()[:16]
        print(f"[check_clean_room] LICENSE Apache-2.0 verified (sha256={digest}...)")

    if not notice_path.is_file():
        errors.append("Missing root NOTICE file.")
    else:
        notice_text = notice_path.read_text(encoding="utf-8", errors="replace")
        if "Clean-Room Provenance Declaration" not in notice_text:
            errors.append("NOTICE missing 'Clean-Room Provenance Declaration'.")
        if "Apache-2.0" not in notice_text:
            errors.append("NOTICE missing Apache-2.0 attribution.")

    return errors


def check_forbidden_dependencies(repo_root: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    scanned = 0
    dep_files = (
        repo_root / "pyproject.toml",
        repo_root / "uv.lock",
        repo_root / "requirements-neuron-linux-x86_64.txt",
    )
    for dep_file in dep_files:
        if not dep_file.is_file():
            continue
        scanned += 1
        content = dep_file.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(content.splitlines(), start=1):
            for pat in FORBIDDEN_VLLM_PATTERNS:
                if pat.search(line):
                    rel = dep_file.relative_to(repo_root)
                    errors.append(
                        f"Forbidden vllm-neuron dependency reference in {rel}:{line_no}: {line.strip()}"
                    )
    return scanned, errors


def _check_python_imports(path: Path, rel: Path, text: str) -> list[str]:
    violations: list[str] = []
    try:
        tree = ast.parse(text, filename=str(rel))
    except SyntaxError:
        return violations
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(
                    alias.name == pref or alias.name.startswith(f"{pref}.")
                    for pref in FORBIDDEN_IMPORT_PREFIXES
                ):
                    violations.append(
                        f"Forbidden upstream import '{alias.name}' in {rel}:{node.lineno}"
                    )
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and any(
                node.module == pref or node.module.startswith(f"{pref}.")
                for pref in FORBIDDEN_IMPORT_PREFIXES
            )
        ):
            violations.append(
                f"Forbidden upstream import from '{node.module}' in {rel}:{node.lineno}"
            )
    return violations


def check_clean_source_trees(repo_root: Path) -> tuple[int, list[str]]:
    """Scan src/ and control_plane/ for disallowed copied upstream headers or symbols.

    Note: Attributed external references remain explicitly permitted in docs/ and
    benchmarks/reference_baselines.json per docs/CLEAN_ROOM_LOG.md.
    """
    errors: list[str] = []
    scanned = 0
    for rel_dir in ("src", "control_plane"):
        base = repo_root / rel_dir
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.suffix not in {".py", ".ts", ".tsx", ".js", ".mjs", ".toml", ".yaml", ".yml"}:
                continue
            scanned += 1
            rel = path.relative_to(repo_root)
            text = path.read_text(encoding="utf-8", errors="replace")
            if path.suffix == ".py":
                errors.extend(_check_python_imports(path, rel, text))
            for line_no, line in enumerate(text.splitlines(), start=1):
                for pat in FORBIDDEN_UPSTREAM_COPY_PATTERNS:
                    if pat.search(line):
                        errors.append(
                            f"Disallowed upstream symbol/reference in {rel}:{line_no}: {line.strip()}"
                        )
                for pat in FORBIDDEN_VLLM_PATTERNS:
                    if pat.search(line) and not NEGATIVE_DOCTOR_CHECK_ALLOWLIST.search(line):
                        errors.append(
                            f"Disallowed vllm-neuron reference in {rel}:{line_no}: {line.strip()}"
                        )
    return scanned, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Apache-2.0 clean-room boundary.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    errors: list[str] = []
    errors.extend(check_license_and_notice(repo_root))
    dep_scanned, dep_errors = check_forbidden_dependencies(repo_root)
    src_scanned, src_errors = check_clean_source_trees(repo_root)
    errors.extend(dep_errors)
    errors.extend(src_errors)

    print(
        f"[check_clean_room] dep_files_scanned={dep_scanned} "
        f"src_files_scanned={src_scanned} violations={len(errors)}"
    )
    if errors:
        for err in errors:
            print(f"  VIOLATION: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
