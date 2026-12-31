#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anti-mockup, anti-stub, anti-slop, real-CI-compile, and kernel-config hygiene scanner."""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

# Built dynamically so this checker file itself stays clean under self-scans.
_MARKER_TODO = "TO" + "DO"
_MARKER_FIXME = "FIX" + "ME"
_SLOP_CYAN = "#00F" + "0FF"
_FAKE_STABLEHLO_FN = "build_" + "stablehlo_mlir"
_FAKE_STABLEHLO_OP = "stablehlo." + "dot_general"
_FAKE_MLIR_MAIN = "func.func " + "public @main"

CODE_SCAN_ROOTS = ("src", "control_plane/src", "dashboard/src")
TEST_SCAN_ROOTS = ("tests",)
KERNEL_ROOT = "src/nki_box/kernels"
CI_SCRIPTS_ROOT = "scripts/ci"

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
    r"pytest\.mark\.(?:gate2_trn2|silicon|nki_sdk|gate3_p2p|gate3_chaos)"
)

# Forbidden synthetic-graph & fake-allocator patterns inside CI compilation harnesses.
RE_FAKE_CI_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(re.escape(_FAKE_STABLEHLO_FN)),
        "synthetic StableHLO MLIR generator in CI compile script (must compile real src/nki_box/kernels/ @nki.jit kernels)",
    ),
    (
        re.compile(re.escape(_FAKE_STABLEHLO_OP)),
        "synthetic stablehlo.dot_general IR in CI compile script (must compile real src/nki_box/kernels/ @nki.jit kernels)",
    ),
    (
        re.compile(re.escape(_FAKE_MLIR_MAIN)),
        "synthetic MLIR func.func @main in CI compile script (must compile real src/nki_box/kernels/ @nki.jit kernels)",
    ),
    (
        re.compile(r"--optlevel.*linear|linear.*--optlevel|\"2\"\s+if\s+allocator\s*==\s*\"linear\"", re.IGNORECASE),
        "fake allocator-to-optlevel mapping in CI compile script (must pass real CompileConfig)",
    ),
)

# Config/mode parameter names and builders that kernel functions must NEVER silently discard.
PROTECTED_KERNEL_CONFIG_NAMES: frozenset[str] = frozenset(
    {
        "dequant_mode",
        "allocator_mode",
        "compute_dtype",
        "compile_config",
        "use_fp8_double_row",
        "use_scalar_alu_dequant",
        "causal",
        "kv_block_size",
        "build_compile_config",
    }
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


def scan_ci_compile_scripts(repo_root: Path) -> tuple[int, list[str]]:
    """Reject synthetic StableHLO MLIR generation or fake allocator flags in CI compile scripts."""
    scanned = 0
    violations: list[str] = []
    ci_dir = repo_root / CI_SCRIPTS_ROOT
    if not ci_dir.is_dir():
        return scanned, violations

    for path in sorted(ci_dir.glob("compile_*.py")):
        scanned += 1
        rel = path.relative_to(repo_root)
        text = path.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for pat, reason in RE_FAKE_CI_PATTERNS:
                if pat.search(line):
                    violations.append(f"{rel}:{line_no}: {reason}")

        # Ensure CI compile scripts actually import from nki_box.kernels
        try:
            tree = ast.parse(text, filename=str(rel))
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno}: syntax error: {exc.msg}")
            continue

        imports_real_kernels = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("nki_box.kernels"):
                imports_real_kernels = True
                break
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("nki_box.kernels"):
                        imports_real_kernels = True
                        break
        if not imports_real_kernels:
            violations.append(
                f"{rel}:1: CI compile script does not import real kernels from nki_box.kernels"
            )
    return scanned, violations


def _expr_references_protected_config(expr: ast.AST) -> str | None:
    if isinstance(expr, ast.Name) and expr.id in PROTECTED_KERNEL_CONFIG_NAMES:
        return expr.id
    if isinstance(expr, ast.Call):
        fn = expr.func
        if isinstance(fn, ast.Name) and fn.id in PROTECTED_KERNEL_CONFIG_NAMES:
            return f"{fn.id}(...)"
        if isinstance(fn, ast.Attribute) and fn.attr in PROTECTED_KERNEL_CONFIG_NAMES:
            return f"{fn.attr}(...)"
    return None


def scan_kernel_ignored_config(repo_root: Path) -> tuple[int, list[str]]:
    """Reject `_ = <config/mode>` or `del <config/mode>` discards inside `src/nki_box/kernels/`."""
    scanned = 0
    violations: list[str] = []
    kernel_dir = repo_root / KERNEL_ROOT
    if not kernel_dir.is_dir():
        return scanned, violations

    for path in sorted(kernel_dir.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        scanned += 1
        rel = path.relative_to(repo_root)
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text, filename=str(rel))
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno}: syntax error: {exc.msg}")
            continue

        for node in ast.walk(tree):
            # Detect `_ = dequant_mode` or `_ = build_compile_config(...)`
            if isinstance(node, ast.Assign):
                is_discard = all(
                    isinstance(t, ast.Name) and t.id == "_" for t in node.targets
                )
                if is_discard:
                    hit = _expr_references_protected_config(node.value)
                    if hit is not None:
                        violations.append(
                            f"{rel}:{node.lineno}: kernel discards config/mode '{hit}' via `_ = ...`"
                        )
            # Detect `del dequant_mode` / `del allocator_mode`
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in PROTECTED_KERNEL_CONFIG_NAMES:
                        violations.append(
                            f"{rel}:{node.lineno}: kernel discards config/mode '{target.id}' via `del`"
                        )
    return scanned, violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan repository for stubs, slop hex, bad skips, fake CI compile, and ignored kernel configs."
    )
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
    ci_count, ci_violations = scan_ci_compile_scripts(repo_root)
    kernel_count, kernel_violations = scan_kernel_ignored_config(repo_root)
    all_violations = code_violations + test_violations + ci_violations + kernel_violations

    print(
        f"[anti_mockup_check] code_files_scanned={code_count} "
        f"test_files_scanned={test_count} ci_compile_scripts_scanned={ci_count} "
        f"kernel_files_scanned={kernel_count} violations={len(all_violations)}"
    )
    if all_violations:
        for item in all_violations:
            print(f"  VIOLATION: {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
