# SPDX-License-Identifier: Apache-2.0
"""Rule-0 Grounded Neuron Hardware Telemetry Collector (returns None in CPU sim mode)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Literal

from nki_box.contracts.hardware import HardwareProfile, load_hardware_profile
from nki_box.contracts.placement import PlacementPlan
from nki_box.contracts.telemetry import ChipTelemetry


def detect_neuron_devices(dev_dir: Path = Path("/dev")) -> list[str]:
    """Return sorted paths to physical ``/dev/neuron*`` devices if present on this host."""
    if not dev_dir.is_dir():
        return []
    return sorted(str(p) for p in dev_dir.glob("neuron*"))


class NeuronTelemetryCollector:
    """Collects per-chip Neuron telemetry from physical silicon or returns Rule-0 ``None`` frames.

    On CPU-only machines or simulation runs, every unmeasured sensor field
    (``lnc_utilization_pct``, ``hbm_used_gib``, ``temp_celsius``, ``neuronlink_errors``)
    remains strictly ``None`` — never fabricated.
    """

    def __init__(
        self,
        *,
        dev_dir: Path = Path("/dev"),
        hardware_profile: HardwareProfile | None = None,
    ) -> None:
        self._dev_dir = dev_dir
        self._hardware_profile = hardware_profile

    def _resolve_profile(self, plan: PlacementPlan) -> HardwareProfile | None:
        if self._hardware_profile is not None:
            return self._hardware_profile
        try:
            return load_hardware_profile(plan.hardware_profile)
        except FileNotFoundError:
            return None

    def _chip_geometry(self, plan: PlacementPlan) -> tuple[int, int, float]:
        profile = self._resolve_profile(plan)
        lncs_per_chip = max(1, plan.total_lncs // max(1, plan.total_chips))
        if profile is not None:
            return max(1, profile.torus_cols), lncs_per_chip, profile.hbm_gib_per_chip
        cols = 4 if plan.total_chips > 1 else 1
        hbm_per_chip = (
            round(
                sum(slc.total_hbm_gib for slc in plan.slices)
                / max(1, sum(len(st.chips) for slc in plan.slices for st in slc.stages)),
                2,
            )
            if plan.slices
            else 96.0
        )
        return cols, lncs_per_chip, hbm_per_chip

    def has_physical_silicon(self) -> bool:
        return bool(detect_neuron_devices(self._dev_dir))

    def _build_chip_lookup(
        self,
        plan: PlacementPlan,
    ) -> dict[int, tuple[str | None, int | None]]:
        lookup: dict[int, tuple[str | None, int | None]] = {}
        for slc in plan.slices:
            for stage in slc.stages:
                for coord in stage.chips:
                    lookup[coord.chip_id] = (slc.pool_id, stage.stage_id)
        return lookup

    def parse_neuron_monitor_snapshot(
        self,
        raw_snapshot: dict[str, Any],
        plan: PlacementPlan,
        *,
        kernel_engine: Literal["nki-native", "nkilib", "torchneuron-fallback", "cpu-sim"] = "nki-native",
    ) -> list[ChipTelemetry]:
        """Parse a genuine ``neuron-monitor`` JSON document without inventing missing fields."""
        lookup = self._build_chip_lookup(plan)
        hw_data = raw_snapshot.get("neuron_hardware_info") or {}
        nc_counters = raw_snapshot.get("neuroncore_counters") or {}
        mem_used = raw_snapshot.get("memory_used") or {}
        hw_errors = raw_snapshot.get("neuron_hw_counters") or {}

        per_nc_util: dict[int, float] = {}
        nc_map = nc_counters.get("neuroncores_in_use") or {}
        if isinstance(nc_map, dict):
            for nc_key, nc_val in nc_map.items():
                try:
                    nc_idx = int(nc_key)
                except ValueError:
                    continue
                if isinstance(nc_val, dict) and nc_val.get("neuroncore_utilization") is not None:
                    per_nc_util[nc_idx] = float(nc_val["neuroncore_utilization"])

        per_chip_hbm_gib: dict[int, float] = {}
        hbm_by_dev = mem_used.get("neuron_runtime_used_bytes_per_device") or {}
        if isinstance(hbm_by_dev, dict):
            for dev_key, byte_val in hbm_by_dev.items():
                try:
                    dev_idx = int(dev_key)
                except ValueError:
                    continue
                if byte_val is not None:
                    per_chip_hbm_gib[dev_idx] = round(float(byte_val) / (1024.0**3), 3)

        per_chip_temp: dict[int, float] = {}
        temps = hw_data.get("device_temperatures_celsius") or {}
        if isinstance(temps, dict):
            for dev_key, temp_val in temps.items():
                try:
                    per_chip_temp[int(dev_key)] = float(temp_val)
                except (TypeError, ValueError):
                    continue

        per_chip_errors: dict[int, int] = {}
        link_errs = hw_errors.get("neuronlink_errors_per_device") or {}
        if isinstance(link_errs, dict):
            for dev_key, err_val in link_errs.items():
                try:
                    per_chip_errors[int(dev_key)] = int(err_val)
                except (TypeError, ValueError):
                    continue

        torus_cols, lncs_per_chip, hbm_total_gib = self._chip_geometry(plan)
        frames: list[ChipTelemetry] = []
        for chip_id in range(plan.total_chips):
            pool_id, stage_id = lookup.get(chip_id, (None, None))
            lnc_utils: list[float | None] = [
                per_nc_util.get(chip_id * lncs_per_chip + offset)
                for offset in range(lncs_per_chip)
            ]
            frames.append(
                ChipTelemetry(
                    chip_id=chip_id,
                    row=chip_id // torus_cols,
                    col=chip_id % torus_cols,
                    pool_id=pool_id,
                    stage_id=stage_id,
                    lnc_utilization_pct=lnc_utils,
                    hbm_used_gib=per_chip_hbm_gib.get(chip_id),
                    hbm_total_gib=hbm_total_gib,
                    temp_celsius=per_chip_temp.get(chip_id),
                    neuronlink_errors=per_chip_errors.get(chip_id),
                    kernel_engine=kernel_engine,
                    neff_sha256_prefix=None,
                )
            )
        return frames

    def collect(
        self,
        plan: PlacementPlan,
        mode: Literal["silicon", "sim"] = "sim",
    ) -> list[ChipTelemetry]:
        """Collect chip telemetry: live driver probe on physical silicon, pure None in sim mode."""
        if mode == "silicon" and self.has_physical_silicon():
            raw = self._probe_neuron_monitor()
            if raw is not None:
                return self.parse_neuron_monitor_snapshot(raw, plan, kernel_engine="nki-native")

        lookup = self._build_chip_lookup(plan)
        torus_cols, lncs_per_chip, hbm_total_gib = self._chip_geometry(plan)
        engine: Literal["nki-native", "cpu-sim"] = "cpu-sim" if mode == "sim" else "nki-native"
        return [
            ChipTelemetry(
                chip_id=chip_id,
                row=chip_id // torus_cols,
                col=chip_id % torus_cols,
                pool_id=lookup.get(chip_id, (None, None))[0],
                stage_id=lookup.get(chip_id, (None, None))[1],
                lnc_utilization_pct=[None] * lncs_per_chip,
                hbm_used_gib=None,
                hbm_total_gib=hbm_total_gib,
                temp_celsius=None,
                neuronlink_errors=None,
                kernel_engine=engine,
                neff_sha256_prefix=None,
            )
            for chip_id in range(plan.total_chips)
        ]

    def _probe_neuron_monitor(self) -> dict[str, Any] | None:
        try:
            proc = subprocess.run(
                ["neuron-monitor", "-c", "1"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            first_line = proc.stdout.strip().splitlines()[0]
            parsed = json.loads(first_line)
            return parsed if isinstance(parsed, dict) else None
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            return None
