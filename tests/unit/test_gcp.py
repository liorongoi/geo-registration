"""Ground control points entered by hand (georeg.gcp)."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
import pytest
import rasterio.warp
from hypothesis import given, settings
from hypothesis import strategies as st
from rasterio.crs import CRS

from georeg.gcp import (
    CLICK_PX,
    MIN_CHECK_POINTS,
    Source,
    check_gcps,
    parse_gcps,
    read_gcps,
    report_gcps,
)
from georeg.geometry.bias import RpcBias
from georeg.geometry.synthetic import ground_points, scene_model

MODEL = scene_model()
HEADER = "id,image,line,sample,lon,lat,x,y,epsg,height,source,accuracy_m,use,source_name"


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(HEADER + "\n" + text)))


def test_a_file_of_points_in_both_forms(tmp_path: Path) -> None:
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), CRS.from_epsg(32636), [35.2], [31.7])
    path = tmp_path / "gcps.csv"
    path.write_text(HEADER + "\n"
                    "p1,eo,10.5,20.25,35.1,31.6,,,,400,gnss,0.05,check,survey 2026\n"
                    f"p2,eo,30,40,,,{x[0]},{y[0]},32636,,orthophoto,1.5,,ortho A\n"
                    "p1,side,1,2,35,31,,,,,ORTHOPHOTO,2,control,\n",
                    encoding="utf-8-sig")  # fmt: skip
    got = read_gcps(path, ["eo", "side", "other"])
    assert set(got) == {"eo", "side"}
    eo = got["eo"]
    assert eo.ids == ("p1", "p2")
    assert eo.line.tolist() == [10.5, 30.0]
    assert eo.lon[1] == pytest.approx(35.2)
    assert eo.lat[1] == pytest.approx(31.7)
    assert eo.height[0] == 400.0
    assert np.isnan(eo.height[1])  # the DEM's
    assert eo.source == (Source.GNSS, Source.ORTHOPHOTO)
    assert eo.check.tolist() == [True, False]  # control by default
    assert eo.source_name == ("survey 2026", "ortho A")
    assert got["side"].source == (Source.ORTHOPHOTO,)


@pytest.mark.parametrize(
    ("row", "match"),
    [
        ("p,eo,1,2,35,31,,,,,gnss,0.1,,", "no image"),  # eo is not in the mission below
        (",side,1,2,35,31,,,,,gnss,0.1,,", "id must be"),
        ("p,side,a,2,35,31,,,,,gnss,0.1,,", "line is not a number"),
        ("p,side,1,inf,35,31,,,,,gnss,0.1,,", "sample must be finite"),
        ("p,side,1,2,35,,,,,,gnss,0.1,,", "lat is missing"),
        ("p,side,1,2,200,31,,,,,gnss,0.1,,", "WGS 84 degrees"),
        ("p,side,1,2,,,1,2,4.5,,gnss,0.1,,", "EPSG code"),
        ("p,side,1,2,,,1,2,99999,,gnss,0.1,,", "unknown CRS"),
        # Found by fuzzing: PROJ refuses a point far outside a UTM zone.
        ("p,side,1,2,,,50000040,40000,32636,,gnss,0.1,,", "'p': x, y are outside EPSG:32636"),
        # ... and gives a plausible but wrong lon, lat for a northing of 1e12.
        ("p,side,1,2,,,500000,1e12,32636,,gnss,0.1,,", "'p': x, y are outside EPSG:32636"),
        ("p,side,1,2,35,31,,,,,lidar,0.1,,", "source must be one of orthophoto, gnss"),
        ("p,side,1,2,35,31,,,,,gnss,0,,", "accuracy_m must be over 0"),
        ("p,side,1,2,35,31,,,,,gnss,,,", "accuracy_m is missing"),
        ("p,side,1,2,35,31,,,,,gnss,0.1,both,", "use must be one of control, check"),
        ("p,side,1,2,35,31,,,,,gnss,0.1,,\np,side,3,4,35,31,,,,,gnss,0.1,,", "twice"),
    ],
)
def test_a_row_it_cannot_use_is_named(row: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_gcps(_rows(row), ["side"])


class NoHeights:
    """A DEM with no height anywhere."""

    def heights(self, lon: object, lat: object) -> np.ndarray:
        return np.full(np.shape(lon), np.nan)


def _points(n: int, seed: int, check_every: int = 2) -> str:
    lon, lat, h = ground_points(MODEL, n, seed=seed)
    line, samp = (v.tolist() for v in MODEL.ground_to_image(lon, lat, h))
    lon, lat, h = lon.tolist(), lat.tolist(), h.tolist()
    return "\n".join(
        f"p{k},img,{line[k]!r},{samp[k]!r},{lon[k]!r},{lat[k]!r},,,,{h[k]!r},gnss,0.05,"
        f"{'check' if k % check_every == 0 else 'control'},"
        for k in range(n)
    )


def test_points_measured_through_the_true_model_have_no_residual() -> None:
    g = parse_gcps(_rows(_points(8, seed=1)), ["img"])["img"]
    c = check_gcps(g, MODEL, None, g.height, gsd_m=0.5)
    assert np.abs(c.residuals_m).max() < 1e-6
    assert not c.outlier.any()
    assert c.checks == 4
    assert c.ce90_m is not None
    assert c.ce90_m < 1e-6
    entry = report_gcps(g, c)
    assert (entry["control"], entry["check"], entry["outliers"]) == (4, 4, 0)
    assert entry["points"][0]["use"] == "check"  # type: ignore[index]


def test_a_point_off_by_far_more_than_its_accuracy_is_an_outlier() -> None:
    g = parse_gcps(_rows(_points(8, seed=2)), ["img"])["img"]
    g.line[0] += 30.0  # a check point, mis-clicked by 30 px (15 m)
    c = check_gcps(g, MODEL, None, g.height, gsd_m=0.5)
    assert c.outlier.tolist() == [True] + [False] * 7
    assert c.residuals_m[0, 0] == pytest.approx(-15.0)
    assert c.ce90_m is not None
    assert c.ce90_m > 5.0  # flagged, but never dropped from the check


def test_too_few_check_points_give_no_ce90() -> None:
    g = parse_gcps(_rows(_points(MIN_CHECK_POINTS, seed=3, check_every=99)), ["img"])["img"]
    c = check_gcps(g, MODEL, None, g.height, gsd_m=0.5)
    assert (c.checks, c.ce90_m, c.rmse_m) == (1, None, None)


def test_points_off_the_image_or_the_dem_are_refused() -> None:
    g = parse_gcps(_rows("a,img,10,20,35,31,,,,,gnss,0.1,,"), ["img"])["img"]
    with pytest.raises(ValueError, match="'a' is outside the image"):
        g.heights_from(NoHeights(), (10, 100))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'a' has no height"):
        g.heights_from(NoHeights(), (100, 100))  # type: ignore[arg-type]


def test_a_point_switched_off_is_neither_control_nor_check() -> None:
    rows = _rows("a,img,10,20,35,31,,,,5,gnss,0.1,control,\n"
                 "b,img,10,20,35,31,,,,5,gnss,0.1,check,\n"
                 "c,img,5000,20,35,31,,,,,gnss,0.1,off,")  # fmt: skip
    g = parse_gcps(rows, ["img"])["img"]
    assert (g.control.tolist(), g.check.tolist(), g.off.tolist()) == (
        [True, False, False], [False, True, False], [False, False, True])  # fmt: skip
    # off the image and the DEM, but switched off: it fails nothing
    h = g.heights_from(NoHeights(), (100, 100))  # type: ignore[arg-type]
    assert h[:2].tolist() == [5.0, 5.0]
    entry = report_gcps(g, check_gcps(g, MODEL, None, h, gsd_m=0.5))
    assert (entry["control"], entry["check"], entry["off"]) == (1, 1, 1)
    assert [p["use"] for p in entry["points"]] == ["control", "check", "off"]  # type: ignore[attr-defined]


def test_an_unreadable_file_is_an_input_error(tmp_path: Path) -> None:
    path = tmp_path / "gcps.csv"
    path.write_text(HEADER + "\na,img," + "1" * 200_000 + ",2,35,31,,,,,gnss,0.1,,\n")
    with pytest.raises(ValueError, match="GCP file, line 1: field larger"):
        read_gcps(path, ["img"])


def test_weights_follow_accuracy_and_measuring() -> None:
    g = parse_gcps(_rows("a,img,1,2,35,31,,,,,gnss,0.05,,\nb,img,1,2,35,31,,,,,orthophoto,2,,"),
                   ["img"])["img"]  # fmt: skip
    w = g.weights(gsd_m=0.5)
    assert w[0] == pytest.approx(1.0 / (0.1**2 + CLICK_PX**2))
    assert w[1] == pytest.approx(1.0 / (4.0**2 + CLICK_PX**2))
    assert w[0] > 10 * w[1]


@settings(max_examples=30, deadline=None)
@given(st.floats(-20, 20), st.floats(-20, 20), st.integers(0, 2**16))
def test_a_shift_shows_in_every_point(dl: float, ds: float, seed: int) -> None:
    """Under a shifted model every point is off by the shift (in metres, at the GSD)."""
    g = parse_gcps(_rows(_points(6, seed=seed)), ["img"])["img"]
    bias = RpcBias((dl, 0.0, 0.0), (ds, 0.0, 0.0))
    c = check_gcps(g, MODEL, bias, g.height, gsd_m=2.0)
    np.testing.assert_allclose(c.residuals_m, np.tile([2.0 * dl, 2.0 * ds], (6, 1)), atol=1e-6)
