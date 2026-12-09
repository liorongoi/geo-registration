from __future__ import annotations

import warnings

import pytest
import torch

from georeg.compute import (
    DeviceKind,
    peak_memory_bytes,
    reset_peak_memory,
    select_device,
    synchronize,
)
from georeg.compute import device as device_mod


def test_cpu_is_always_available() -> None:
    dev = select_device("cpu")
    assert dev.kind is DeviceKind.CPU
    assert not dev.is_gpu
    assert dev.half_dtype is torch.float32
    assert str(dev).startswith("cpu:")
    synchronize(dev)
    reset_peak_memory(dev)
    assert peak_memory_bytes(dev) is None


def test_env_var_selects_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(device_mod.ENV_VAR, "cpu")
    assert select_device().kind is DeviceKind.CPU


def test_argument_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(device_mod.ENV_VAR, "bogus")
    assert select_device("cpu").kind is DeviceKind.CPU


def test_unknown_device_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown device"):
        select_device("tpu")


def test_missing_device_raises_instead_of_falling_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_mod, "_available", lambda kind: kind is DeviceKind.CPU)
    with pytest.raises(RuntimeError, match="not available"):
        select_device("cuda")
    with pytest.raises(RuntimeError, match="not available"):
        select_device("mps")


def test_auto_prefers_cuda_then_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[DeviceKind] = []

    def fake_build(kind: DeviceKind, index: int) -> object:
        built.append(kind)
        return kind

    monkeypatch.setattr(device_mod, "_build", fake_build)
    monkeypatch.setattr(device_mod, "_available", lambda kind: kind is not DeviceKind.CUDA)
    assert select_device("auto") is DeviceKind.MPS
    monkeypatch.setattr(device_mod, "_available", lambda kind: kind is DeviceKind.CPU)
    assert select_device("auto") is DeviceKind.CPU
    monkeypatch.setattr(device_mod, "_available", lambda kind: True)
    assert select_device("auto") is DeviceKind.CUDA


def test_cuda_index_out_of_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_mod, "_available", lambda kind: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="out of range"):
        select_device("cuda:3")


@pytest.mark.gpu
def test_gpu_device_roundtrip() -> None:
    dev = select_device("auto")
    x = torch.ones(16, device=dev.torch_device, dtype=dev.half_dtype)
    reset_peak_memory(dev)
    y = (x * 2).sum()
    synchronize(dev)
    assert float(y) == 32.0
    assert dev.half_dtype in (torch.float16, torch.bfloat16)
    assert (peak_memory_bytes(dev) or 0) >= 0


@pytest.mark.parametrize(
    ("req", "msg"), [("cuda:first", "cuda:N"), ("mps:1", "only cuda"), ("cpu:3", "only cuda")]
)
def test_malformed_device_strings(req: str, msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        select_device(req)


def test_mps_probe_swallows_paravirtual_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    def warn_and_fail() -> bool:
        warnings.warn("Skipping device Apple Paravirtual device", UserWarning, stacklevel=1)
        return False

    monkeypatch.setattr(torch.backends.mps, "is_available", warn_and_fail)
    assert device_mod._available(DeviceKind.MPS) is False  # no warning escapes (-W error)
