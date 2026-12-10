from __future__ import annotations

import numpy as np
import pytest

from georeg.geometry.synthetic import texture
from georeg.matching import cpu_route
from georeg.matching.cpu_route import CpuRouteParams, match_tile_cpu
from georeg.matching.prealign import PreAlign, prealign


def _pair(dx: int, dy: int, size: int = 512, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """EO and orthophoto tiles where orthophoto position = EO position + (dx, dy)."""
    m = 200
    big = texture((size + 2 * m, size + 2 * m), seed)
    eo = big[m : m + size, m : m + size]
    ref = big[m - dy : m - dy + size, m - dx : m - dx + size]
    return eo, ref


@pytest.mark.parametrize(("dx", "dy"), [(0, 0), (-141, 57), (90, -120), (3, 7)])
def test_prealign_finds_the_offset(dx: int, dy: int) -> None:
    eo, ref = _pair(dx, dy)
    p = prealign(eo, ref)
    assert p.offset == pytest.approx((dx, dy), abs=2.0)
    assert p.peak > 0.2
    exact = prealign(eo, ref, downsample=1)
    assert exact.offset == pytest.approx((dx, dy), abs=0.5)  # SIFT refines further


def test_prealign_unrelated_tiles_have_a_low_peak() -> None:
    a, b = texture((512, 512), 1), texture((512, 512), 2)
    assert prealign(a, b).peak < CpuRouteParams().min_peak


def test_prealign_ignores_invalid_pixels() -> None:
    eo, ref = _pair(40, -25)
    eo = eo.copy()
    eo[:, :128] = np.nan  # no-data strip
    weight = np.ones_like(ref)
    weight[300:, :] = 0.0
    p = prealign(eo, ref, ref_weight=weight)
    assert p.offset == pytest.approx((40, -25), abs=2.0)
    assert prealign(np.full((64, 64), np.nan), ref[:64, :64]).peak < 0.5


def test_prealign_argument_checks() -> None:
    a = np.zeros((64, 64), np.float32)
    with pytest.raises(ValueError, match="same shape"):
        prealign(a, a[:32])
    with pytest.raises(ValueError, match="weight must have the same shape"):
        prealign(a, a, eo_weight=a[:32])
    with pytest.raises(ValueError, match="downsample"):
        prealign(a, a, downsample=0)
    with pytest.raises(ValueError, match="too small"):
        prealign(a, a, downsample=32)
    with pytest.raises(ValueError, match="2-D"):
        prealign(np.zeros((8, 8, 3)), np.zeros((8, 8, 3)))
    with pytest.raises(ValueError, match="min_peak"):
        CpuRouteParams(min_peak=1.5)
    with pytest.raises(ValueError, match="downsample"):
        CpuRouteParams(downsample=0)


def test_cpu_route_matches_beyond_the_search_radius() -> None:
    eo, ref = _pair(-141, 57)
    r = match_tile_cpu(eo, ref)
    assert r.used_offset
    assert r.matches.count > 50
    assert r.matches.affine is not None
    np.testing.assert_allclose(r.matches.affine[:, 2], [-141, 57], atol=0.2)
    d = r.matches.ref_xy - r.matches.eo_xy
    np.testing.assert_allclose(
        d, np.broadcast_to([-141.0, 57.0], d.shape), atol=1.5
    )  # MAGSAC++ threshold


def test_cpu_route_without_a_clear_peak_searches_around_zero() -> None:
    eo, ref = _pair(5, -4)
    r = match_tile_cpu(eo, ref, params=CpuRouteParams(min_peak=1.0))
    assert not r.used_offset
    assert r.matches.count > 50  # the offset is within the search radius anyway


def test_cpu_route_falls_back_to_zero_when_the_offset_finds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eo, ref = _pair(5, -4)
    # A confident but wrong offset, as an aliased peak on repetitive texture would give.
    monkeypatch.setattr(cpu_route, "prealign", lambda *a, **k: PreAlign((180.0, 0.0), 0.5))
    r = match_tile_cpu(eo, ref)
    assert not r.used_offset
    assert r.matches.count > 50


def test_prealign_uses_the_weight_threshold() -> None:
    eo, ref = _pair(40, -25)
    faint = np.full_like(ref, 0.3)  # below SIFT's min_weight 0.5: left out
    assert prealign(eo, ref, ref_weight=faint).peak < 0.1
    assert prealign(eo, ref, ref_weight=faint, min_weight=0.2).peak > 0.2
