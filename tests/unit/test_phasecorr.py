from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.nn.functional import conv2d

from georeg.compute import select_device
from georeg.matching.phasecorr import phase_correlate


def _texture(size: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    img = torch.randn(1, 1, size, size, generator=gen)
    kernel = torch.ones(1, 1, 5, 5) / 25.0
    return conv2d(img, kernel, padding=2)[0, 0]


def _fourier_shift(img: torch.Tensor, dy: float, dx: float) -> torch.Tensor:
    """Exact sub-pixel translation: out[y, x] = img[y - dy, x - dx] (circular)."""
    h, w = img.shape
    ky = torch.fft.fftfreq(h)[:, None]
    kx = torch.fft.fftfreq(w)[None, :]
    spec = torch.fft.fft2(img) * torch.exp(-2j * torch.pi * (ky * dy + kx * dx))
    return torch.fft.ifft2(spec).real


def _pair(shifts: torch.Tensor, tile: int = 128, seed: int = 0) -> tuple[torch.Tensor, ...]:
    big = _texture(tile * 2, seed)
    lo, hi = tile // 2, tile // 2 + tile
    ref = big[lo:hi, lo:hi].expand(len(shifts), tile, tile).clone()
    mov = torch.stack(
        [_fourier_shift(big, float(dy), float(dx))[lo:hi, lo:hi] for dy, dx in shifts]
    )
    return ref, mov


def test_integer_shift_is_exact_without_window() -> None:
    img = _texture(64, 1)
    mov = torch.roll(img, shifts=(5, -7), dims=(0, 1))
    res = phase_correlate(img, mov, window=False)
    assert res.shift.shape == (2,)
    torch.testing.assert_close(res.shift, torch.tensor([5.0, -7.0]), atol=1e-3, rtol=0)
    assert res.peak.item() > 0.99


def test_subpixel_accuracy_on_windowed_tiles() -> None:
    gen = torch.Generator().manual_seed(7)
    shifts = torch.rand(32, 2, generator=gen) * 20 - 10
    ref, mov = _pair(shifts)
    res = phase_correlate(ref, mov)
    err = (res.shift - shifts).abs()
    assert err.mean() < 0.01
    assert err.max() < 0.05


@settings(max_examples=25, deadline=None)
@given(
    dy=st.floats(min_value=-20, max_value=20, allow_nan=False),
    dx=st.floats(min_value=-20, max_value=20, allow_nan=False),
)
def test_any_shift_within_a_tenth_of_a_pixel(dy: float, dx: float) -> None:
    ref, mov = _pair(torch.tensor([[dy, dx]]), tile=128, seed=3)
    res = phase_correlate(ref, mov)
    assert (res.shift[0] - torch.tensor([dy, dx])).abs().max() < 0.1


def test_noise_lowers_peak_but_keeps_shift() -> None:
    ref, mov = _pair(torch.tensor([[2.25, -3.5]]))
    gen = torch.Generator().manual_seed(11)
    noisy = mov + 0.5 * mov.std() * torch.randn(mov.shape, generator=gen)
    clean = phase_correlate(ref, mov)
    res = phase_correlate(ref, noisy)
    assert res.peak.item() < clean.peak.item()
    assert (res.shift[0] - torch.tensor([2.25, -3.5])).abs().max() < 0.25


def test_unrelated_tiles_have_low_peak() -> None:
    res = phase_correlate(_texture(128, 1), _texture(128, 2))
    assert res.peak.item() < 0.1


def test_non_square_tiles_and_half_input() -> None:
    img = _texture(128, 4)[:, :96].contiguous()
    mov = torch.roll(img, shifts=(-3, 4), dims=(0, 1))
    res = phase_correlate(img.half(), mov.half(), window=False)
    torch.testing.assert_close(res.shift, torch.tensor([-3.0, 4.0]), atol=0.05, rtol=0)


@pytest.mark.parametrize(
    ("a", "b", "msg"),
    [
        (torch.zeros(8, 8), torch.zeros(8, 9), "shape mismatch"),
        (torch.zeros(8), torch.zeros(8), "expected"),
        (torch.zeros(2, 2), torch.zeros(2, 2), "at least 3"),
    ],
)
def test_bad_input(a: torch.Tensor, b: torch.Tensor, msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        phase_correlate(a, b)


@pytest.mark.gpu
def test_gpu_matches_cpu() -> None:
    dev = select_device("auto")
    ref, mov = _pair(torch.tensor([[1.5, -2.25], [-6.0, 3.75]]))
    cpu = phase_correlate(ref, mov)
    gpu = phase_correlate(ref.to(dev.torch_device), mov.to(dev.torch_device))
    torch.testing.assert_close(gpu.shift.cpu(), cpu.shift, atol=1e-3, rtol=0)
