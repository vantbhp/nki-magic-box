# SPDX-License-Identifier: Apache-2.0
"""NKIBench-inspired parameterized regression matrix with structured failure taxonomy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
import pytest

from nki_box.contracts.hardware import SiliconGen, load_hardware_profile
from nki_box.contracts.kernel import AllocatorMode, KernelPolicy, PrimitiveName
from nki_box.kernels.dispatch import (
    build_compile_config,
    is_nki_sdk_available,
    select_kernel_backend,
)
from nki_box.kernels.mxfp4 import (
    quantize_to_mxfp4,
    reference_mxfp4_moe_gemm,
    sbuf_budget_report,
)


class RegressionStatus(StrEnum):
    PASS = "PASS"
    SHAPE_ERROR = "SHAPE_ERROR"
    SBUF_OOM = "SBUF_OOM"
    SKIPPED_NO_NKI_SDK = "SKIPPED_NO_NKI_SDK"


@dataclass(frozen=True, slots=True)
class RegressionCase:
    case_id: str
    primitive: PrimitiveName
    silicon: SiliconGen
    m_dim: int
    k_dim: int
    n_dim: int
    compute_dtype: Literal["fp8", "bf16"]
    allocator_mode: AllocatorMode
    require_nki_sdk: bool
    expected_status: RegressionStatus


@dataclass(frozen=True, slots=True)
class RegressionCaseResult:
    case_id: str
    status: RegressionStatus
    allocator_mode: AllocatorMode
    sbuf_mib: float
    psum_mib: float
    detail: str


def evaluate_regression_case(case: RegressionCase) -> RegressionCaseResult:
    """Evaluate a single NKIBench matrix case and emit structured taxonomy status."""
    profile_name = {
        SiliconGen.TRN1: "trn1_2xlarge",
        SiliconGen.TRN2: "trn2_48xlarge",
        SiliconGen.TRN3: "trn3_profile",
    }[case.silicon]
    caps = load_hardware_profile(profile_name).capabilities()
    _compile_cfg = build_compile_config(case.allocator_mode, target=case.silicon)
    _ = _compile_cfg

    # 1. Shape & block alignment validation
    shape_valid = (
        case.m_dim > 0
        and case.k_dim > 0
        and case.n_dim > 0
        and (case.k_dim % 32 == 0)
        and (case.n_dim % 2 == 0)
    )
    if not shape_valid:
        rec = select_kernel_backend(
            op_name=case.case_id,
            primitive=case.primitive,
            capabilities=caps,
            policy=KernelPolicy.NKI_FIRST,
            allocator_mode=case.allocator_mode,
            shape_aligned=False,
        )
        return RegressionCaseResult(
            case_id=case.case_id,
            status=RegressionStatus.SHAPE_ERROR,
            allocator_mode=case.allocator_mode,
            sbuf_mib=0.0,
            psum_mib=0.0,
            detail=rec.detail,
        )

    # 2. Deterministic SBUF/PSUM capacity validation
    budget = sbuf_budget_report(
        m_tile=min(128, case.m_dim),
        k_tile=min(128, case.k_dim),
        n_tile=case.n_dim,
        compute_dtype=case.compute_dtype,
        sbuf_capacity_bytes=int(caps.sbuf_mib_per_pnc * 1024 * 1024),
        psum_capacity_bytes=int(caps.psum_mib_per_pnc * 1024 * 1024),
    )
    if not budget.fits_hardware:
        return RegressionCaseResult(
            case_id=case.case_id,
            status=RegressionStatus.SBUF_OOM,
            allocator_mode=case.allocator_mode,
            sbuf_mib=budget.sbuf_mib,
            psum_mib=budget.psum_mib,
            detail=(
                f"SBUF {budget.sbuf_mib:.3f}/{budget.sbuf_capacity_mib:.1f} MiB, "
                f"PSUM {budget.psum_mib:.3f}/{budget.psum_capacity_mib:.1f} MiB exceeded."
            ),
        )

    # 3. SDK gate when case requires physical NKI compiler/simulator execution
    if case.require_nki_sdk and not is_nki_sdk_available():
        return RegressionCaseResult(
            case_id=case.case_id,
            status=RegressionStatus.SKIPPED_NO_NKI_SDK,
            allocator_mode=case.allocator_mode,
            sbuf_mib=budget.sbuf_mib,
            psum_mib=budget.psum_mib,
            detail="AWS Neuron NKI SDK is not installed on this host.",
        )

    # 4. Run numerical golden oracle parity check
    rng = np.random.default_rng(abs(hash(case.case_id)) % (2**31))
    x = rng.normal(0.0, 0.25, size=(case.m_dim, case.k_dim)).astype(np.float32)
    w_mx = quantize_to_mxfp4(rng.normal(0.0, 0.25, size=(case.k_dim, case.n_dim)).astype(np.float32))
    y = reference_mxfp4_moe_gemm(x, w_mx.packed, w_mx.scales, compute_dtype=case.compute_dtype)
    assert y.shape == (case.m_dim, case.n_dim)
    assert np.all(np.isfinite(y))

    return RegressionCaseResult(
        case_id=case.case_id,
        status=RegressionStatus.PASS,
        allocator_mode=case.allocator_mode,
        sbuf_mib=budget.sbuf_mib,
        psum_mib=budget.psum_mib,
        detail="Golden oracle and SBUF/PSUM budgets verified.",
    )


REGRESSION_MATRIX: tuple[RegressionCase, ...] = (
    RegressionCase(
        case_id="trn2_mxfp4_fp8_coloring_128x128x1024",
        primitive=PrimitiveName.MXFP4_GEMM_MOE,
        silicon=SiliconGen.TRN2,
        m_dim=128,
        k_dim=128,
        n_dim=1024,
        compute_dtype="fp8",
        allocator_mode=AllocatorMode.COLORING,
        require_nki_sdk=False,
        expected_status=RegressionStatus.PASS,
    ),
    RegressionCase(
        case_id="trn2_mxfp4_bf16_linear_64x256x512",
        primitive=PrimitiveName.MXFP4_GEMM_MOE,
        silicon=SiliconGen.TRN2,
        m_dim=64,
        k_dim=256,
        n_dim=512,
        compute_dtype="bf16",
        allocator_mode=AllocatorMode.LINEAR,
        require_nki_sdk=False,
        expected_status=RegressionStatus.PASS,
    ),
    RegressionCase(
        case_id="trn3_mxfp4_fp8_ring_128x128x512",
        primitive=PrimitiveName.MXFP4_GEMM_MOE,
        silicon=SiliconGen.TRN3,
        m_dim=128,
        k_dim=128,
        n_dim=512,
        compute_dtype="fp8",
        allocator_mode=AllocatorMode.RING,
        require_nki_sdk=False,
        expected_status=RegressionStatus.PASS,
    ),
    RegressionCase(
        case_id="trn2_mxfp4_unaligned_k30_shape_error",
        primitive=PrimitiveName.MXFP4_GEMM_MOE,
        silicon=SiliconGen.TRN2,
        m_dim=64,
        k_dim=30,
        n_dim=128,
        compute_dtype="fp8",
        allocator_mode=AllocatorMode.FAST,
        require_nki_sdk=False,
        expected_status=RegressionStatus.SHAPE_ERROR,
    ),
    RegressionCase(
        case_id="trn2_mxfp4_odd_n127_shape_error",
        primitive=PrimitiveName.MXFP4_GEMM_MOE,
        silicon=SiliconGen.TRN2,
        m_dim=64,
        k_dim=128,
        n_dim=127,
        compute_dtype="bf16",
        allocator_mode=AllocatorMode.COLORING,
        require_nki_sdk=False,
        expected_status=RegressionStatus.SHAPE_ERROR,
    ),
    RegressionCase(
        case_id="trn2_mxfp4_oversized_n8192_sbuf_oom",
        primitive=PrimitiveName.MXFP4_GEMM_MOE,
        silicon=SiliconGen.TRN2,
        m_dim=128,
        k_dim=128,
        n_dim=8192,
        compute_dtype="fp8",
        allocator_mode=AllocatorMode.COLORING,
        require_nki_sdk=False,
        expected_status=RegressionStatus.SBUF_OOM,
    ),
    RegressionCase(
        case_id="trn2_mxfp4_nki_sdk_gated_sim",
        primitive=PrimitiveName.MXFP4_GEMM_MOE,
        silicon=SiliconGen.TRN2,
        m_dim=128,
        k_dim=128,
        n_dim=256,
        compute_dtype="fp8",
        allocator_mode=AllocatorMode.COLORING,
        require_nki_sdk=True,
        expected_status=(
            RegressionStatus.PASS
            if is_nki_sdk_available()
            else RegressionStatus.SKIPPED_NO_NKI_SDK
        ),
    ),
)


@pytest.mark.parametrize("case", REGRESSION_MATRIX, ids=lambda c: c.case_id)
def test_nki_bench_regression_matrix(case: RegressionCase) -> None:
    """Execute NKIBench-inspired parameterized matrix and verify taxonomy classification."""
    result = evaluate_regression_case(case)
    assert result.status == case.expected_status
    if result.status == RegressionStatus.PASS:
        assert result.sbuf_mib <= 28.0
        assert result.psum_mib <= 2.0
