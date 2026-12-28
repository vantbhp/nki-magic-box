#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify AWS Neuron SDK, NKI, PyTorch, and device parity between Gate 1 CI and Gate 2 host."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any


def run_cmd(cmd: list[str]) -> tuple[int, str]:
    if shutil.which(cmd[0]) is None:
        return 127, ""
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return proc.returncode, (proc.stdout or proc.stderr).strip()


def pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def detect_neuron_devices() -> list[str]:
    sys_dir = Path("/sys/devices/virtual/neuron_device")
    if not sys_dir.is_dir():
        return []
    return sorted(p.name for p in sys_dir.iterdir() if p.name.startswith("neuron"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Neuron SDK & silicon parity on host.")
    parser.add_argument(
        "--expected-compiler-version",
        default=None,
        help="Optional expected neuronx-cc version string from Gate 1 manifest.json.",
    )
    parser.add_argument(
        "--require-silicon",
        action="store_true",
        help="Fail non-zero if physical /sys/devices/virtual/neuron_device entries are absent.",
    )
    args = parser.parse_args(argv)

    cc_code, cc_out = run_cmd(["neuronx-cc", "--version"])
    ls_code, ls_out = run_cmd(["neuron-ls", "--json-output"])
    devices = detect_neuron_devices()

    compiler_line = cc_out.splitlines()[0] if cc_code == 0 and cc_out else None
    report: dict[str, Any] = {
        "platform": f"{platform.system()}-{platform.machine()}",
        "python_version": platform.python_version(),
        "env_lnc_config": os.environ.get("NEURON_LOGICAL_NC_CONFIG"),
        "env_platform_override": os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE"),
        "neuronx_cc_version": compiler_line,
        "packages": {
            "torch": pkg_version("torch"),
            "nki": pkg_version("nki"),
            "neuronx-cc": pkg_version("neuronx-cc"),
            "neuronx-distributed-inference": pkg_version("neuronx-distributed-inference"),
            "nkilib": pkg_version("nkilib"),
            "vllm-neuron": pkg_version("vllm-neuron"),
        },
        "neuron_devices_detected": devices,
        "neuron_ls_available": ls_code == 0,
        "neuron_ls_raw_len": len(ls_out),
    }

    errors: list[str] = []
    if report["packages"]["vllm-neuron"] is not None:
        errors.append("Clean-room violation: forbidden 'vllm-neuron' package is installed.")

    if args.expected_compiler_version and compiler_line != args.expected_compiler_version:
        errors.append(
            f"Compiler ABI mismatch: expected '{args.expected_compiler_version}', "
            f"found '{compiler_line}'"
        )

    if args.require_silicon and len(devices) == 0:
        errors.append("No physical AWS Neuron devices found under /sys/devices/virtual/neuron_device.")

    report["errors"] = errors
    report["parity_ok"] = len(errors) == 0
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
