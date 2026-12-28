# SPDX-License-Identifier: Apache-2.0
"""Unit tests verifying `scripts/ci/anti_mockup_check.py` catches synthetic CI MLIR and ignored kernel configs."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_anti_mockup_module() -> object:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "anti_mockup_check.py"
    spec = importlib.util.spec_from_file_location("anti_mockup_check_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_anti_mockup_catches_synthetic_ci_stablehlo_and_fake_optlevel(tmp_path: Path) -> None:
    mod = _load_anti_mockup_module()
    ci_dir = tmp_path / "scripts" / "ci"
    ci_dir.mkdir(parents=True)
    bad_script = ci_dir / "compile_fake.py"
    bad_script.write_text(
        "# SPDX-License-Identifier: Apache-2.0\n"
        "def build_stablehlo_mlir():\n"
        '    return "func.func public @main() { stablehlo.dot_general }"\n'
        'opt = "2" if allocator == "linear" else "1"\n',
        encoding="utf-8",
    )

    scanned, violations = mod.scan_ci_compile_scripts(tmp_path)  # type: ignore[attr-defined]
    assert scanned == 1
    assert any("synthetic StableHLO MLIR generator" in v for v in violations)
    assert any("synthetic stablehlo.dot_general" in v for v in violations)
    assert any("fake allocator-to-optlevel mapping" in v for v in violations)
    assert any("does not import real kernels" in v for v in violations)


def test_anti_mockup_catches_ignored_kernel_config_params(tmp_path: Path) -> None:
    mod = _load_anti_mockup_module()
    k_dir = tmp_path / "src" / "nki_box" / "kernels" / "mxfp4"
    k_dir.mkdir(parents=True)
    bad_kernel = k_dir / "bad_kernel.py"
    bad_kernel.write_text(
        "# SPDX-License-Identifier: Apache-2.0\n"
        "def simulate_bad(x, dequant_mode, allocator_mode):\n"
        "    _ = dequant_mode\n"
        "    _ = build_compile_config(allocator_mode)\n"
        "    return x\n",
        encoding="utf-8",
    )

    scanned, violations = mod.scan_kernel_ignored_config(tmp_path)  # type: ignore[attr-defined]
    assert scanned == 1
    assert any("dequant_mode" in v for v in violations)
    assert any("build_compile_config(...)" in v for v in violations)
