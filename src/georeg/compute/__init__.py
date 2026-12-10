"""Compute backends: pick the GPU (CUDA or Apple MPS) or fall back to CPU."""

from georeg.compute.device import (
    ComputeDevice,
    DeviceKind,
    peak_memory_bytes,
    reset_peak_memory,
    select_device,
    synchronize,
)

__all__ = [
    "ComputeDevice",
    "DeviceKind",
    "peak_memory_bytes",
    "reset_peak_memory",
    "select_device",
    "synchronize",
]
