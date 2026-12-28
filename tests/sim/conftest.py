# SPDX-License-Identifier: Apache-2.0
"""Pytest fixtures enforcing real `nki.simulate` execution without silent fallback."""

from __future__ import annotations

import pytest

from nki_box.kernels.dispatch import is_nki_sdk_available, is_nki_simulator_env_enabled


@pytest.fixture
def require_nki_sim() -> None:
    """Require real `nki.simulate`; FAIL loudly if `NKI_SIMULATOR=1` without NKI SDK."""
    if not is_nki_sdk_available():
        if is_nki_simulator_env_enabled():
            pytest.fail(
                "NKI_SIMULATOR=1 is set, but AWS Neuron NKI SDK (`nki.simulate`) is unavailable "
                "on this host. Refusing to silently skip or fall back to NumPy."
            )
        pytest.skip("Requires AWS Neuron NKI SDK (Linux x86_64)")
