# SPDX-License-Identifier: Apache-2.0
"""Hardware specification contracts for AWS Trainium (trn1 / trn2 / trn3)."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class SiliconGen(StrEnum):
    TRN1 = "trn1"
    TRN2 = "trn2"
    TRN3 = "trn3"


class TopologyKind(StrEnum):
    TORUS_2D_4X4 = "torus_2d_4x4"
    SINGLE_CHIP = "single_chip"


class ChipCoord(BaseModel):
    row: int = Field(ge=0, le=3)
    col: int = Field(ge=0, le=3)

    @property
    def chip_id(self) -> int:
        return self.row * 4 + self.col

    def lnc_ids(self, lncs_per_chip: int = 4) -> list[int]:
        base = self.chip_id * lncs_per_chip
        return [base + idx for idx in range(lncs_per_chip)]


class CapabilityMatrix(BaseModel):
    silicon: SiliconGen
    supports_lnc2: bool
    supports_nc_n_gather: bool
    supports_dma_transpose: bool
    supports_hw_nc_matmul_mx: bool
    supports_fp8_e4m3: bool
    sbuf_mib_per_pnc: float
    sbuf_partitions: int = 128
    psum_mib_per_pnc: float = 2.0


class HardwareProfile(BaseModel):
    profile_id: str
    instance_type: str
    silicon: SiliconGen
    neuroncore_arch: str
    chips: int = Field(ge=1)
    physical_cores_per_chip: int = Field(ge=1)
    default_lnc: Literal[1, 2]
    lncs_per_chip: int = Field(ge=1)
    total_lncs: int = Field(ge=1)
    hbm_gib_per_chip: float = Field(gt=0.0)
    hbm_gib_per_lnc: float = Field(gt=0.0)
    total_hbm_gib: float = Field(gt=0.0)
    hbm_bandwidth_tb_s_per_chip: float = Field(gt=0.0)
    sbuf_mib_per_pnc: float = Field(gt=0.0)
    sbuf_partitions: int = Field(default=128)
    psum_mib_per_pnc: float = Field(default=2.0)
    topology_kind: TopologyKind
    torus_rows: int = Field(ge=1, le=4)
    torus_cols: int = Field(ge=1, le=4)
    legal_lnc_strides: list[int]
    interconnect: str
    host_vcpus: int = Field(ge=1)
    host_ram_gib: float = Field(gt=0.0)
    nvme_scratch_gib: float = Field(ge=0.0)
    efa_gbps: int = Field(ge=0)
    native_dtypes: list[str]
    hardware_mx_matmul: bool = False
    runtime_reserve_gib_per_lnc: float = Field(default=2.0, ge=0.0)

    @property
    def usable_hbm_gib_per_lnc(self) -> float:
        return max(0.0, self.hbm_gib_per_lnc - self.runtime_reserve_gib_per_lnc)

    def capabilities(self) -> CapabilityMatrix:
        return CapabilityMatrix(
            silicon=self.silicon,
            supports_lnc2=self.silicon in (SiliconGen.TRN2, SiliconGen.TRN3),
            supports_nc_n_gather=self.silicon in (SiliconGen.TRN2, SiliconGen.TRN3),
            supports_dma_transpose=self.silicon in (SiliconGen.TRN2, SiliconGen.TRN3),
            supports_hw_nc_matmul_mx=self.hardware_mx_matmul,
            supports_fp8_e4m3="fp8_e4m3" in self.native_dtypes,
            sbuf_mib_per_pnc=self.sbuf_mib_per_pnc,
            sbuf_partitions=self.sbuf_partitions,
            psum_mib_per_pnc=self.psum_mib_per_pnc,
        )


def _default_hardware_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "hardware"


def load_hardware_profile(name_or_path: str | Path) -> HardwareProfile:
    """Load a verified HardwareProfile YAML by profile name or explicit file path."""
    candidate = Path(name_or_path)
    if not candidate.exists():
        stem = str(name_or_path).replace(".", "_")
        if not stem.endswith(".yaml"):
            stem = f"{stem}.yaml"
        candidate = _default_hardware_dir() / stem
    if not candidate.exists():
        raise FileNotFoundError(f"Hardware profile not found: {name_or_path} (tried {candidate})")
    raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    return HardwareProfile.model_validate(raw)
