"""Device selection for GPU work.

The engine runs on NVIDIA GPUs in production (CUDA) and on Apple Silicon (MPS) during
development. Code asks for a :class:`ComputeDevice` once and passes it around, so no
module hard-codes ``"cuda"``.

Selection order: the ``GEOREG_DEVICE`` environment variable or the ``prefer`` argument,
then CUDA, then MPS, then CPU.
"""

from __future__ import annotations

import os
import platform
import subprocess
import warnings
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import torch

ENV_VAR: Final = "GEOREG_DEVICE"


class DeviceKind(StrEnum):
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"


@dataclass(frozen=True, slots=True)
class ComputeDevice:
    """A resolved device with the precision policy that goes with it."""

    kind: DeviceKind
    torch_device: torch.device
    name: str
    #: dtype for learned matchers under autocast (FP16/BF16 on GPU, FP32 on CPU).
    half_dtype: torch.dtype

    @property
    def is_gpu(self) -> bool:
        return self.kind is not DeviceKind.CPU

    def __str__(self) -> str:
        return f"{self.kind.value}:{self.name}"


def cpu_model() -> str:
    """Marketing name of the CPU (e.g. "Apple M3 Max", "AMD EPYC 9354")."""
    system = platform.system()
    try:
        if system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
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
    return platform.processor() or platform.machine() or "cpu"


def _available(kind: DeviceKind) -> bool:
    if kind is DeviceKind.CUDA:
        return torch.cuda.is_available()
    if kind is DeviceKind.MPS:
        # On virtual Macs (CI runners) PyTorch warns that the paravirtual GPU lacks
        # Metal 2.0 and reports MPS as unavailable. The answer is all we need.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return torch.backends.mps.is_available()
    return True


def _build(kind: DeviceKind, index: int) -> ComputeDevice:
    if kind is DeviceKind.CUDA:
        dev = torch.device("cuda", index)
        # Ampere and newer (L40S included) run BF16 at full rate; it needs no loss scaling.
        half = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return ComputeDevice(kind, dev, torch.cuda.get_device_name(dev), half)
    if kind is DeviceKind.MPS:
        # FP16 is the fast path on Apple GPUs; BF16 support depends on the macOS version.
        # The Apple GPU is part of the chip, so the chip name identifies it.
        return ComputeDevice(kind, torch.device("mps"), cpu_model(), torch.float16)
    return ComputeDevice(kind, torch.device("cpu"), cpu_model(), torch.float32)


def cuda_count() -> int:
    """How many CUDA GPUs this process may use (``CUDA_VISIBLE_DEVICES`` counts); 0 without
    CUDA."""
    return torch.cuda.device_count() if _available(DeviceKind.CUDA) else 0


def select_device(prefer: str | None = None) -> ComputeDevice:
    """Return the best available device, or the one asked for.

    ``prefer`` (or ``$GEOREG_DEVICE``) may be ``cuda``, ``cuda:N``, ``mps``, ``cpu`` or
    ``auto``. Asking for a device that is not present raises instead of silently
    falling back, because a benchmark on the wrong device is worse than no benchmark.
    """
    request = (prefer or os.environ.get(ENV_VAR) or "auto").strip().lower()
    if request == "auto":
        for kind in (DeviceKind.CUDA, DeviceKind.MPS):
            if _available(kind):
                return _build(kind, 0)
        return _build(DeviceKind.CPU, 0)

    name, _, idx = request.partition(":")
    try:
        kind = DeviceKind(name)
    except ValueError:
        choices = ", ".join(k.value for k in DeviceKind)
        raise ValueError(f"unknown device {request!r}; expected auto, {choices}") from None
    if idx and kind is not DeviceKind.CUDA:
        raise ValueError(f"device {request!r}: only cuda takes an index (cuda:N)")
    try:
        index = int(idx) if idx else 0
    except ValueError:
        raise ValueError(f"device {request!r}: expected cuda:N with N a number") from None
    if not _available(kind):
        raise RuntimeError(f"device {request!r} was requested but is not available")
    if kind is DeviceKind.CUDA and not 0 <= index < torch.cuda.device_count():
        raise RuntimeError(f"CUDA device index {index} out of range")
    return _build(kind, index)


def synchronize(device: ComputeDevice) -> None:
    """Block until queued GPU work is done, so wall-clock timings are honest."""
    if device.kind is DeviceKind.CUDA:
        torch.cuda.synchronize(device.torch_device)
    elif device.kind is DeviceKind.MPS:
        torch.mps.synchronize()


def reset_peak_memory(device: ComputeDevice) -> None:
    """Start a new peak-memory window (CUDA only; a no-op elsewhere)."""
    if device.kind is DeviceKind.CUDA:
        torch.cuda.reset_peak_memory_stats(device.torch_device)


def peak_memory_bytes(device: ComputeDevice) -> int | None:
    """Peak device memory since the last reset, or ``None`` when the backend lacks it.

    MPS has no peak counter; the driver's current allocation is the closest proxy.
    """
    if device.kind is DeviceKind.CUDA:
        return int(torch.cuda.max_memory_allocated(device.torch_device))
    if device.kind is DeviceKind.MPS:
        return int(torch.mps.driver_allocated_memory())
    return None
