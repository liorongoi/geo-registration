"""Compute backends: pick the GPU (CUDA or Apple MPS) or fall back to CPU; cap worker threads."""

from georeg.compute.device import (
    ComputeDevice,
    DeviceKind,
    peak_memory_bytes,
    reset_peak_memory,
    select_device,
    synchronize,
)
from georeg.compute.limits import WorkerLimits, apply_limits, detect_limits, thread_env

__all__ = [
    "ComputeDevice",
    "DeviceKind",
    "WorkerLimits",
    "apply_limits",
    "detect_limits",
    "peak_memory_bytes",
    "reset_peak_memory",
    "select_device",
    "synchronize",
    "thread_env",
]
