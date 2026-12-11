from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio
import rasterio.warp
from affine import Affine
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin

from georeg.geometry._kernels import F64
from georeg.geometry.height import Grid, HeightService
from georeg.geometry.ortho import TargetGrid, orthorectify, read_reference
from georeg.geometry.rpc import RpcModel
from georeg.geometry.synthetic import SMALL_SCENE, open_rpc_image, scene_model, texture
from georeg.qa.metrics import check_error
from georeg.qa.verify import (
    CheckBlocks,
    Family,
    VerifyParams,
    VerifyResult,
    block_shifts,
    gdal_ortho,
    outliers,
    verifier_family,
    verify,
)

MODEL = scene_model(scene=SMALL_SCENE)
UTM36N = CRS.from_epsg(32636)
DEM_T = from_origin(35.20, 31.78, 0.0005, 0.0005)
_lon = DEM_T.c + (np.arange(40) + 0.5) * DEM_T.a
_lat = DEM_T.f + (np.arange(40) + 0.5) * DEM_T.e
DEM = 400.0 + 10000.0 * (_lon[np.newaxis, :] - 35.21) + 5000.0 * (_lat[:, np.newaxis] - 31.77)
HEIGHTS = HeightService.from_dem(Grid(DEM.astype(np.float32), DEM_T), None)


def _grid(size: int = 600) -> TargetGrid:
    x, y = rasterio.warp.transform(CRS.from_epsg(4326), UTM36N, [35.21], [31.77])
    half = size / 2
    return TargetGrid(UTM36N, from_origin(x[0] - half, y[0] + half, 1.0, 1.0), size, size)


@dataclass(frozen=True)
class Shift:
    """An image-space correction: a constant (line, samp) offset."""

    dl: float
    ds: float

    def correction(self, model: RpcModel, line: F64, samp: F64) -> tuple[F64, F64]:
        return np.full_like(line, self.dl), np.full_like(samp, self.ds)


@pytest.fixture(scope="module")
def scene(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, TargetGrid]:
    d = tmp_path_factory.mktemp("verify")
    img = d / "eo.tif"
    data = (1000.0 + 400.0 * texture((1000, 1000), seed=3)).astype(np.float32)
    open_rpc_image(img, MODEL, data[np.newaxis]).close()
    grid = _grid()
    with _open(img) as src:
        ortho = orthorectify(src, MODEL, HEIGHTS, grid)
    ref = d / "ref.tif"
    with rasterio.open(ref, "w", driver="GTiff", width=grid.width, height=grid.height,
                       count=1, dtype="float32", crs=grid.crs, transform=grid.transform,
                       nodata=np.nan) as dst:  # fmt: skip
        dst.write(ortho.values, 1)
    return img, ref, grid


def _open(path: Path) -> rasterio.io.DatasetReader:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        return rasterio.open(path)


# ---------------------------------------------------------------- families


def test_verifier_family_differs_from_the_run() -> None:
    assert verifier_family([Family.CLASSICAL]) == Family.AREA
    assert verifier_family(["learned"]) == Family.AREA
    assert verifier_family([Family.AREA]) == Family.CLASSICAL
    assert verifier_family([Family.AREA, Family.CLASSICAL]) is None
    with pytest.raises(ValueError, match="magic"):
        verifier_family(["magic"])


# ---------------------------------------------------------------- check blocks


def test_regular_blocks_are_centred() -> None:
    b = CheckBlocks.regular(_grid(1000), size=100, spacing=350)
    assert (b.rows, b.cols) == (3, 3)
    w = b.windows
    assert len(w) == 9
    # 1000 - (2 * 350 + 100) = 200 spare pixels, half on each side.
    assert (w[0].row_off, w[0].col_off) == (100, 100)
    assert (w[-1].row_off + 100, w[-1].col_off + 100) == (900, 900)
    assert CheckBlocks.regular(_grid(1000), size=100, spacing=300).rows == 4  # exact fit
    assert CheckBlocks.regular(_grid(50), size=100, spacing=300).windows == []
    with pytest.raises(ValueError, match="size"):
        CheckBlocks.regular(_grid(), size=4)
    with pytest.raises(ValueError, match="spacing"):
        CheckBlocks.regular(_grid(), size=64, spacing=32)
    x, y = b.centres()
    t = b.grid.transform
    assert (x[0], y[0]) == (t.c + 150 * t.a, t.f + 150 * t.e)
    assert x.size == y.size == 9


def test_check_within_a_mask() -> None:
    """The check over some blocks (an AOI's) recomputes its error and possibility there."""
    res = np.array([[1.0, 0.0]] * 6 + [[np.nan, np.nan], [5.0, 0.0], [9.0, 9.0]])
    rejected = np.zeros(9, bool)
    rejected[8] = True
    usable = np.ones(9, bool)
    kept = res[:8][np.isfinite(res[:8, 0])]
    whole = VerifyResult(Family.AREA, res, check_error(kept[:, 0], kept[:, 1]), True,
                         rejected, usable)  # fmt: skip
    p = VerifyParams(min_blocks=5)
    first = whole.within(np.arange(9) < 6, p)
    assert (first.error.n, first.error.ce90, first.possible, first.usable) == (6, 1.0, True, 6)
    rest = whole.within(np.arange(9) >= 6, p)
    assert (rest.error.n, rest.measured, rest.usable, rest.possible) == (1, 2, 3, False)


def test_held_out_matches_brute_force() -> None:
    grid = _grid(1000)
    b = CheckBlocks.regular(grid, size=100, spacing=300)
    rng = np.random.default_rng(0)
    t = grid.transform
    col, row = rng.uniform(-50, 1050, (2, 20_000))
    x, y = t.c + col * t.a, t.f + row * t.e
    got = b.held_out(x, y, buffer_m=40.0)
    want = np.zeros_like(got)
    for w in b.windows:
        dx = np.maximum(np.maximum(w.col_off - col, col - (w.col_off + w.width)), 0)
        dy = np.maximum(np.maximum(w.row_off - row, row - (w.row_off + w.height)), 0)
        want |= np.hypot(dx, dy) <= 40.0
    np.testing.assert_array_equal(got, want)
    assert 0.1 < got.mean() < 0.9
    # NaN points are never held out; a grid with no blocks holds nothing out.
    assert not b.held_out([np.nan], [y[0]]).any()
    assert not CheckBlocks.regular(_grid(50), size=100).held_out(x, y).any()


def test_held_out_rejects() -> None:
    b = CheckBlocks.regular(_grid(1000), size=100, spacing=300)
    with pytest.raises(ValueError, match="non-negative"):
        b.held_out([0.0], [0.0], buffer_m=-1.0)
    with pytest.raises(ValueError, match="same size"):
        b.held_out([0.0, 1.0], [0.0])
    g = _grid(1000)
    rot = TargetGrid(g.crs, g.transform @ Affine.rotation(10), 1000, 1000)
    with pytest.raises(ValueError, match="north-up"):
        CheckBlocks.regular(rot, size=100, spacing=300)


# ---------------------------------------------------------------- second ortho path


def test_gdal_ortho_agrees_with_main_path(scene: tuple[Path, Path, TargetGrid]) -> None:
    img, ref, grid = scene
    with _open(img) as src, _open(ref) as r:
        sub = TargetGrid(grid.crs, grid.transform, 200, 200)
        ours = r.read(1, window=((0, 200), (0, 200)))
        (gdal,) = gdal_ortho(src, MODEL, None, HEIGHTS, [sub])
    both = np.isfinite(ours) & np.isfinite(gdal)
    assert both.mean() > 0.99
    # Texture spans 400 DN; a 0.05 px offset shows as about 1 DN.
    assert np.median(np.abs(ours[both] - gdal[both])) < 0.5


def test_gdal_ortho_outside_the_image(scene: tuple[Path, Path, TargetGrid]) -> None:
    img, _, grid = scene
    far = TargetGrid(grid.crs, grid.transform @ Affine.translation(5000, 0), 50, 50)
    edge = TargetGrid(grid.crs, grid.transform @ Affine.translation(-250, 0), 100, 20)
    with _open(img) as src:
        out_far, part = gdal_ortho(src, MODEL, None, HEIGHTS, [far, edge])
    assert np.isnan(out_far).all()
    assert np.isnan(part).any()
    assert np.isfinite(part).any()


# ---------------------------------------------------------------- block shifts


@pytest.mark.parametrize("family", [Family.AREA, Family.CLASSICAL])
def test_block_shifts_recover_a_known_offset(family: Family) -> None:
    tex = (1000.0 + 400.0 * texture((300, 300), seed=1)).astype(np.float32)
    ref = tex[20:276, 20:276]
    eo = tex[17:273, 22:278]  # eo[y, x] = ref[y - 3, x + 2]: dx = -2, dy = 3
    holes = ref.copy()
    holes[:64] = np.nan  # too few valid pixels
    got = block_shifts([eo, eo, eo], [ref, holes, ref[:128]], family)
    np.testing.assert_allclose(got[0], [-2.0, 3.0], atol=0.1)
    assert np.isnan(got[1:]).all()


@pytest.mark.parametrize("family", [Family.AREA, Family.CLASSICAL])
def test_block_shifts_are_subpixel(family: Family) -> None:
    """Fractional shifts up to 6 px come back within 0.1 px (phase correlation alone
    was up to 0.5 px off on this smooth, resampled texture)."""
    tex = (1000.0 + 400.0 * texture((400, 400), seed=1)).astype(np.float32)
    ref = tex[100:228, 100:228]
    rng = np.random.default_rng(0)
    for dx, dy in rng.uniform(-6, 6, (10, 2)):
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        eo = cv2.warpAffine(tex, m, (400, 400), flags=cv2.INTER_LINEAR)[100:228, 100:228]
        np.testing.assert_allclose(block_shifts([eo], [ref], family)[0], [dx, dy], atol=0.1)


def test_block_shifts_reject() -> None:
    a = np.zeros((32, 32), np.float32)
    with pytest.raises(ValueError, match="same number"):
        block_shifts([a], [], Family.AREA)
    with pytest.raises(ValueError, match="cannot run"):
        block_shifts([a], [a], Family.LEARNED)
    # Flat blocks: no peak, no features.
    flat = np.ones((64, 64), np.float32)
    for fam in (Family.AREA, Family.CLASSICAL):
        assert np.isnan(block_shifts([flat], [flat], fam, VerifyParams())).all()
    assert np.isnan(block_shifts([], [], Family.AREA)).size == 0
    small = np.ones((8, 8), np.float32)
    assert np.isnan(block_shifts([small], [small], Family.AREA)).all()
    with pytest.raises(ValueError, match="refine_px"):
        VerifyParams(refine_px=0)
    with pytest.raises(ValueError, match="min_measured"):
        VerifyParams(min_measured=0.0)


# ---------------------------------------------------------------- verify


@pytest.mark.parametrize("family", [Family.AREA, Family.CLASSICAL])
def test_verify_correct_rpc_is_accurate(
    scene: tuple[Path, Path, TargetGrid], family: Family
) -> None:
    img, ref, grid = scene
    blocks = CheckBlocks.regular(grid, size=128, spacing=192)
    with _open(img) as src, _open(ref) as r:
        res = verify(src, MODEL, HEIGHTS, r, blocks, correction=None, family=family)
    assert res.family == family
    assert res.residuals_m.shape == (9, 2)
    assert res.error.n == 9
    assert res.error.ce90 < 0.2


def test_verify_sees_an_uncorrected_bias(scene: tuple[Path, Path, TargetGrid]) -> None:
    img, ref, grid = scene
    blocks = CheckBlocks.regular(grid, size=128, spacing=192)
    with _open(img) as src, _open(ref) as r:
        res = verify(src, MODEL, HEIGHTS, r, blocks, correction=Shift(3.0, 0.0), family=Family.AREA)
    # 3 image lines of about 1 m each, the same in every block. Image lines run south,
    # so sampling 3 lines further down puts the ground about 3 m north.
    assert 2.5 < res.error.ce90 < 3.5
    assert np.std(np.hypot(*res.residuals_m.T)) < 0.05
    assert (res.residuals_m[:, 1] > 2.5).all()
    assert res.possible
    assert res.ce90_m == res.error.ce90


def test_verify_measures_errors_beyond_the_ncc_range(
    scene: tuple[Path, Path, TargetGrid],
) -> None:
    img, ref, grid = scene
    blocks = CheckBlocks.regular(grid, size=128, spacing=192)
    with _open(img) as src, _open(ref) as r:
        res = verify(
            src, MODEL, HEIGHTS, r, blocks, correction=Shift(0.0, 40.0), family=Family.AREA
        )
    assert res.possible
    assert 35.0 < res.error.ce90 < 50.0


def test_verify_counts_only_usable_blocks(
    scene: tuple[Path, Path, TargetGrid], monkeypatch: pytest.MonkeyPatch
) -> None:
    import georeg.qa.verify as v  # noqa: PLC0415

    img, ref, grid = scene
    # Blocks over a grid much wider than the image: those past its edge have no data and
    # do not count against min_measured.
    wide = TargetGrid(grid.crs, grid.transform @ Affine.translation(-450, -450), 1500, 1500)
    blocks = CheckBlocks.regular(wide, size=128, spacing=192)
    mem = rasterio.io.MemoryFile()
    with _open(ref) as r, mem.open(driver="GTiff", width=1500, height=1500, count=1,
                                   dtype="float32", crs=wide.crs, transform=wide.transform,
                                   nodata=np.nan) as dst:  # fmt: skip
        big = np.full((1500, 1500), np.nan, np.float32)
        big[450:1050, 450:1050] = r.read(1)
        dst.write(big, 1)
    with _open(img) as src, mem.open() as r2:
        few = VerifyParams(min_blocks=3)
        res = verify(src, MODEL, HEIGHTS, r2, blocks, correction=None, family=Family.AREA,
                     params=few)  # fmt: skip
        # No usable block measured (all below the similarity cut): not possible.
        monkeypatch.setattr(v, "block_shifts", lambda eo, *_a, **_k: np.full((len(eo), 2), np.nan))
        strict = verify(src, MODEL, HEIGHTS, r2, blocks, correction=None, family=Family.AREA,
                        params=few)  # fmt: skip
    mem.close()
    assert 0 < res.usable < 0.5 * len(blocks.windows)
    assert res.error.n == res.usable
    assert res.possible
    assert (strict.error.n, strict.usable) == (0, res.usable)
    assert not strict.possible
    assert strict.ce90_m is None


def test_outliers_reject_false_matches() -> None:
    rng = np.random.default_rng(0)
    res = rng.normal(0.3, 0.5, (30, 2))
    res[[3, 17]] = [[200.0, -150.0], [-300.0, 12.0]]  # locks on repeated texture
    res[5] = np.nan
    bad = outliers(res)
    assert set(np.flatnonzero(bad)) == {3, 17}
    # A residual within the accuracy target is never called false, however tight the rest.
    tight = np.array([[0.0, 0.0], [0.01, 0.0], [0.0, 0.01], [2.9, 0.0]])
    assert not outliers(tight).any()
    assert not outliers(res[:2]).any()  # too few to judge


def test_verify_drops_false_matches_from_ce90(
    scene: tuple[Path, Path, TargetGrid], monkeypatch: pytest.MonkeyPatch
) -> None:
    import georeg.qa.verify as v  # noqa: PLC0415

    real = v.block_shifts

    def one_false_lock(*args: object, **kw: object) -> np.ndarray:
        out = real(*args, **kw)  # type: ignore[arg-type]
        out[0] = [150.0, -120.0]  # pixels: a 1 m grid, so 192 m
        return out

    img, ref, grid = scene
    blocks = CheckBlocks.regular(grid, size=64, spacing=128)
    with _open(img) as src, _open(ref) as r:
        clean = verify(src, MODEL, HEIGHTS, r, blocks, correction=None, family=Family.AREA)
        monkeypatch.setattr(v, "block_shifts", one_false_lock)
        res = verify(src, MODEL, HEIGHTS, r, blocks, correction=None, family=Family.AREA)
    assert not clean.rejected.any()
    assert np.flatnonzero(res.rejected).tolist() == [0]
    assert res.error.n == clean.error.n - 1
    assert res.ce90_m is not None
    assert res.ce90_m < 0.3


def test_verify_needs_the_orthophoto_grid(scene: tuple[Path, Path, TargetGrid]) -> None:
    img, ref, _ = scene
    g = _grid(500)
    half = TargetGrid(g.crs, g.transform @ Affine.translation(0.5, 0.0), 500, 500)
    with _open(img) as src, _open(ref) as r:
        # A pixel-aligned window of the orthophoto's grid (the image footprint) works.
        sub = verify(src, MODEL, HEIGHTS, r, CheckBlocks.regular(g, size=64, spacing=128),
                     correction=None, family=Family.AREA)  # fmt: skip
        assert sub.possible
        assert sub.ce90_m is not None
        assert sub.ce90_m < 0.3
        for bad in (half, TargetGrid(CRS.from_epsg(32637), g.transform, 500, 500)):
            with pytest.raises(ValueError, match="pixel grid"):
                verify(src, MODEL, HEIGHTS, r, CheckBlocks.regular(bad, size=64, spacing=128),
                       correction=None, family=Family.AREA)  # fmt: skip


def test_read_reference_rgb(scene: tuple[Path, Path, TargetGrid], tmp_path: Path) -> None:
    _, ref, grid = scene
    with _open(ref) as r:
        pan = r.read(1)
        profile = r.profile | {"count": 3}
    rgb_path = tmp_path / "rgb.tif"
    with rasterio.open(rgb_path, "w", **profile) as dst:
        dst.write(np.stack([pan, pan * 0.5, pan * 2.0]))
    with _open(rgb_path) as r:
        lum = read_reference(r, grid)
    w = np.array([0.4, 0.4, 0.2])
    expect = pan * (w @ [1.0, 0.5, 2.0]) / w.sum()
    np.testing.assert_allclose(lum, expect, rtol=1e-5, equal_nan=True)
    assert np.isnan(lum).any() == np.isnan(pan).any()


def test_verify_needs_enough_blocks_and_few_rejections(
    scene: tuple[Path, Path, TargetGrid], monkeypatch: pytest.MonkeyPatch
) -> None:
    import georeg.qa.verify as v  # noqa: PLC0415

    img, ref, grid = scene
    blocks = CheckBlocks.regular(grid, size=64, spacing=128)
    real = v.block_shifts

    def region_off(*args: object, **kw: object) -> np.ndarray:
        out = real(*args, **kw)  # type: ignore[arg-type]
        out[: len(out) // 2] += 6.0  # half the scene 6 m off: a miss, not false matches
        return out

    with _open(img) as src, _open(ref) as r:
        few = verify(src, MODEL, HEIGHTS, r, blocks, correction=None, family=Family.AREA,
                     params=VerifyParams(min_blocks=100))  # fmt: skip
        monkeypatch.setattr(v, "block_shifts", region_off)
        miss = verify(src, MODEL, HEIGHTS, r, blocks, correction=None, family=Family.AREA)
    assert few.error.n > 5
    assert not few.possible  # fewer kept blocks than min_blocks
    # The off half is not thrown away as false matches: the check sees the miss.
    assert miss.ce90_m is None or miss.ce90_m > 3.0


def _cross_sensor(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A block pair as from two sensors years apart: tone curve, contrast reversed over
    part of the block, blur and noise; the EO block is shifted by a known (dx, dy)."""
    rng = np.random.default_rng(seed)
    ref = texture((128, 128), seed=seed)
    dx, dy = rng.uniform(-2, 2, 2)
    eo = cv2.warpAffine(ref, np.float32([[1, 0, dx], [0, 1, dy]]), (128, 128),
                        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)  # fmt: skip
    eo = np.clip(eo, 0, None) ** 0.6
    half = cv2.GaussianBlur((np.arange(128) < 64).astype(np.float32)[None, :].repeat(128, 0),
                            (0, 0), 3)  # fmt: skip
    eo = eo * half + (eo.max() + eo.min() - eo) * (1 - half)
    eo = cv2.GaussianBlur(eo, (0, 0), 1.2) + rng.normal(0, 0.02, eo.shape)
    return eo.astype(np.float32), ref, np.array([dx, dy])


def test_edges_measure_across_sensors_where_intensity_fails() -> None:
    pairs = [_cross_sensor(200 + i) for i in range(12)]
    eo, ref = [p[0] for p in pairs], [p[1] for p in pairs]
    truth = np.array([p[2] for p in pairs])

    def errors(similarity: str) -> np.ndarray:
        got = block_shifts(eo, ref, Family.AREA, VerifyParams(similarity=similarity))
        return np.hypot(*(got - truth).T)

    edges, intensity = errors("edges"), errors("intensity")
    assert not (edges[np.isfinite(edges)] > 1.0).any()  # no wrong peak accepted
    assert (edges <= 1.0).sum() >= 9
    assert (edges <= 1.0).sum() > 2 * (intensity <= 1.0).sum()


def test_edges_ignore_the_rim_of_a_no_data_hole() -> None:
    eo, ref, truth = _cross_sensor(300)
    eo[50:58, 60:70] = np.nan  # a hole in one raster only, inside the NCC template
    got = block_shifts([eo], [ref], Family.AREA)[0]
    np.testing.assert_allclose(got, truth, atol=0.5)


def test_similarity_is_checked() -> None:
    with pytest.raises(ValueError, match="phase"):
        VerifyParams(similarity="phase")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_ncc"):
        VerifyParams(min_ncc_edges=1.5)


@pytest.mark.parametrize(
    ("kept", "rejected", "usable", "possible"),
    [
        (108, 10, 216, True),  # half of the usable blocks
        (81, 12, 216, True),  # La Crau fore: under half, but 50 or more kept
        (49, 0, 216, False),  # under half and under 50
        (30, 0, 50, True),  # small scene: over half
        (4, 0, 6, False),  # fewer than min_blocks, however large the share
        (60, 30, 100, False),  # too many false matches rejected
    ],
)
def test_check_possible(kept: int, rejected: int, usable: int, possible: bool) -> None:
    from georeg.qa.verify import check_possible  # noqa: PLC0415

    assert check_possible(kept, rejected, usable, VerifyParams()) is possible


def test_enough_kept_is_checked() -> None:
    with pytest.raises(ValueError, match="enough_kept"):
        VerifyParams(enough_kept=0)
