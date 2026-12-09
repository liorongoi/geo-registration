"""Machine fingerprint: which baseline a run is compared with."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from georeg.compute import ComputeDevice


def _cpu_model() -> str:
    system = platform.system()
    try:
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif system == "Darwin":
            out = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - git from PATH is intended
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


@dataclass(frozen=True, slots=True)
class MachineInfo:
    os: str
    arch: str
    cpu: str
    cpu_count: int
    device_kind: str
    device_name: str
    python: str
    torch: str
    numpy: str

    @property
    def key(self) -> str:
        """Stable baseline key. Library versions are left out on purpose, so that an
        upgrade that slows things down shows up as a regression instead of a new baseline.
        """
        # Apple GPUs are part of the chip, and MPS reports no chip name of its own, so
        # the CPU model (e.g. "Apple M3 Max") identifies the GPU there.
        hw = self.device_name if self.device_kind == "cuda" else self.cpu
        raw = f"{self.os}-{self.arch}-{self.device_kind}-{hw}"
        return re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"key": self.key}


def machine_info(device: ComputeDevice) -> MachineInfo:
    return MachineInfo(
        os=platform.system(),
        arch=platform.machine(),
        cpu=_cpu_model(),
        cpu_count=os.cpu_count() or 1,
        device_kind=device.kind.value,
        device_name=device.name,
        python=sys.version.split()[0],
        torch=torch.__version__,
        numpy=np.__version__,
    )
