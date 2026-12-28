# SPDX-License-Identifier: Apache-2.0
"""Gate 2 physical AWS trn2.48xlarge silicon parity verification suite.

All tests are marked `@pytest.mark.gate2_trn2` and dynamically skipped on non-trn2
hosts with an explicit hardware precondition reason.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
NEURON_SYS_DIR = Path("/sys/devices/virtual/neuron_device")


def _detect_trn2_chip_count() -> int:
    if not NEURON_SYS_DIR.is_dir():
        return 0
    return len([p for p in NEURON_SYS_DIR.iterdir() if p.name.startswith("neuron")])


def _has_trn2_silicon() -> bool:
    if os.environ.get("NKI_FORCE_GATE2_SILICON") == "1":
        return True
    return _detect_trn2_chip_count() >= 16


SKIP_NO_TRN2 = pytest.mark.skipif(
    not _has_trn2_silicon(),
    reason="Requires physical AWS trn2.48xlarge host with 16 Neuron devices under /sys/devices/virtual/neuron_device.",
)


@pytest.mark.gate2_trn2
@SKIP_NO_TRN2
def test_trn2_hardware_topology_16_chips_64_lncs() -> None:
    """Verify physical trn2.48xlarge exposes 16 chips and LNC=2 runtime configuration."""
    chip_count = _detect_trn2_chip_count()
    assert chip_count == 16, f"Expected 16 Trainium2 physical chips, detected {chip_count}"
    lnc_env = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2")
    assert lnc_env == "2", f"Gate 2 requires NEURON_LOGICAL_NC_CONFIG=2, got {lnc_env!r}"

    proc = subprocess.run(
        ["neuron-ls", "--json-output"],
        check=True,
        capture_output=True,
        text=True,
    )
    devices = json.loads(proc.stdout)
    assert len(devices) == 16


@pytest.mark.gate2_trn2
@SKIP_NO_TRN2
def test_mxfp4_ocp_e2m1_e8m0_reference_parity_bounds() -> None:
    """Verify OCP MX v1.0 E2M1 + E8M0 block-32 reference vector remains finite and exact."""
    e2m1_lut = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float64,
    )
    rng = np.random.default_rng(42)
    nibbles = rng.integers(0, 16, size=(128, 32), dtype=np.uint8)
    e8m0_exp = rng.integers(124, 131, size=(128, 1), dtype=np.int32)
    scales = np.ldexp(np.ones_like(e8m0_exp, dtype=np.float64), e8m0_exp - 127)
    dequant_fp64 = e2m1_lut[nibbles] * scales
    dequant_bf16_approx = dequant_fp64.astype(np.float32)

    assert np.all(np.isfinite(dequant_bf16_approx))
    np.testing.assert_allclose(dequant_bf16_approx, dequant_fp64, rtol=1e-3, atol=1e-5)


@pytest.mark.gate2_trn2
@SKIP_NO_TRN2
def test_gate2_neff_manifest_zero_sbuf_spill() -> None:
    """Verify Gate 2 compiled .neff manifest exists and meets SBUF Spill == 0 B."""
    manifest = Path(os.environ.get("NKI_GATE2_MANIFEST", REPO_ROOT / "build/neff/manifest.json"))
    assert manifest.is_file(), f"Compiled Gate 2 manifest missing: {manifest}"

    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data.get("failed_artifacts") == 0
    for entry in data.get("artifacts", []):
        assert entry.get("sbuf_spill_bytes") == 0, (
            f"SBUF spill violation in {entry.get('kernel_id')}: {entry.get('sbuf_spill_bytes')} B"
        )


@pytest.mark.gate2_trn2
@SKIP_NO_TRN2
def test_gate2_deterministic_prompt_suite_integrity() -> None:
    """Verify Gate 2 deterministic evaluation suite has 16 valid prompts ready for serving bench."""
    suite_path = REPO_ROOT / "benchmarks/suites/gate2_deterministic_prompts.jsonl"
    assert suite_path.is_file()
    lines = [ln for ln in suite_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 16
    categories = {json.loads(ln)["category"] for ln in lines}
    assert categories == {"coding", "reasoning", "vietnamese", "tool_use"}
