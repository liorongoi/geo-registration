"""Machine fingerprint: which baseline a run is compared with."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from georeg.compute import ComputeDevice
from georeg.compute.device import cpu_model
from georeg.compute.limits import THREADS_VAR, detect_limits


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
    #: CPU threads the run was capped to with ``$GEOREG_THREADS``, or None when uncapped.
    threads: int | None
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
        raw = f"{self.os}-{self.arch}-{self.device_kind}-{self.device_name}"
        if self.threads is not None:  # a capped run is its own baseline
            raw += f"-t{self.threads}"
        return re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"key": self.key}


def machine_info(device: ComputeDevice) -> MachineInfo:
    return MachineInfo(
        os=platform.system(),
        arch=platform.machine(),
        cpu=cpu_model(),
        cpu_count=os.cpu_count() or 1,
        threads=detect_limits().threads if os.environ.get(THREADS_VAR) else None,
        device_kind=device.kind.value,
        device_name=device.name,
        python=sys.version.split()[0],
        torch=torch.__version__,
        numpy=np.__version__,
    )
