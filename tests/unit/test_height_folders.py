from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
import rasterio.shutil
from pydantic import ValidationError
from rasterio.transform import from_origin

from georeg.connectors.height import (
    MAX_GAPS,
    FolderIndex,
    HeightConfig,
    HeightFolder,
    index_folder,
    index_path,
    load_index,
    plan_heights,
    update_index,
)
from georeg.geometry.height import NO_SOURCE, HeightService
from georeg.jobs.storage import StorageError, StorageRoots


def _tif(  # noqa: PLR0917 (a test helper: corner, size, step, value)
    path: Path,
    w: float,
    n: float,
    size: int,
    step: float,
    value: float,
    *,
    crs: str = "EPSG:4326",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = from_origin(w, n, step, step)
    with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=1,
                       dtype="float32", crs=crs, transform=t, nodata=-9999.0) as dst:  # fmt: skip
        dst.write(np.full((1, size, size), value, np.float32))
    return path


def _dted(path: Path, lon: int, lat: int, value: int) -> Path:
    """A DTED level 0 tile (121 x 121 posts, 30 arc-seconds) over [lon, lon+1] x [lat, lat+1]."""
    step = 1 / 120
    src = _tif(path.with_suffix(".tmp.tif"), lon - step / 2, lat + 1 + step / 2, 121, step,
               value)  # fmt: skip
    rasterio.shutil.copy(src, path, driver="DTED")
    src.unlink()
    return path


@pytest.fixture
def share(tmp_path: Path) -> tuple[StorageRoots, HeightConfig]:
    root = tmp_path / "share"
    # GLO-30-like 1 degree tiles at 0.01 degrees, over 34-36 E, 31-32 N; 36-37 E missing.
    _tif(root / "glo30" / "a" / "N31E034.tif", 34.0, 32.0, 100, 0.01, 100.0)
    _tif(root / "glo30" / "b" / "N31E035.TIF", 35.0, 32.0, 100, 0.01, 110.0)
    (root / "glo30" / "readme.txt").write_text("not a tile")
    (root / "glo30" / "broken.tif").write_bytes(b"not a tiff")
    _tif(root / "glo30" / "utm.tif", 600000, 3500000, 10, 30, 1.0, crs="EPSG:32636")
    # DTED0 over 34-37 E: fills the GLO-30 hole at 36-37 E.
    for lon in (34, 35, 36):
        _dted(root / "dted" / f"e0{lon}" / "n31.dt0", lon, 31, 200 + lon)
    _tif(root / "geoid" / "egm08.tif", 30.0, 35.0, 40, 0.25, 20.0)
    _tif(root / "geoid" / "egm96.tif", 30.0, 35.0, 40, 0.25, 18.0)
    config = HeightConfig.model_validate({
        "folders": [
            {"name": "glo30", "folder": "height:glo30", "datum": "egm2008"},
            {"name": "dted", "folder": "height:dted", "datum": "egm96"},
        ],
        "geoids": {"egm2008": "height:geoid/egm08.tif", "egm96": "height:geoid/egm96.tif"},
    })  # fmt: skip
    return StorageRoots({"height": root}), config


def _indexes(roots: StorageRoots, config: HeightConfig) -> dict[str, FolderIndex]:
    return {f.name: index_folder(f, roots) for f in config.folders}


def test_index_reads_tiles_and_lists_problems(share: tuple[StorageRoots, HeightConfig]) -> None:
    roots, config = share
    glo = index_folder(config.folders[0], roots)
    assert [t.path for t in glo.tiles] == [
        "height:glo30/a/N31E034.tif", "height:glo30/b/N31E035.TIF",
    ]  # fmt: skip
    assert glo.tiles[0].bounds == pytest.approx((34.0, 31.0, 35.0, 32.0))
    assert glo.tiles[0].res == pytest.approx(0.01)
    problems = dict(glo.problems)
    assert set(problems) == {"height:glo30/broken.tif", "height:glo30/utm.tif"}
    assert "geographic" in problems["height:glo30/utm.tif"]
    dted = index_folder(config.folders[1], roots)
    assert len(dted.tiles) == 3
    assert dted.tiles[0].res == pytest.approx(1 / 120)


def test_index_is_kept_and_reused(share: tuple[StorageRoots, HeightConfig], tmp_path: Path) -> None:
    roots, config = share
    folder = config.folders[0]
    cache = tmp_path / "cache"
    first = update_index(folder, roots, cache)
    assert first.reused == 0
    second = update_index(folder, roots, cache)
    assert second.reused == 2
    assert second.tiles == first.tiles
    # A changed file is read again.
    changed = roots.resolve("height:glo30/a/N31E034.tif")
    _tif(changed, 34.0, 32.0, 50, 0.02, 100.0)
    os.utime(changed, ns=(1, 1))
    third = update_index(folder, roots, cache)
    assert third.reused == 1
    assert third.tiles[0].res == pytest.approx(0.02)


def test_kept_index_of_another_folder_or_format_is_ignored(
    share: tuple[StorageRoots, HeightConfig], tmp_path: Path
) -> None:
    roots, config = share
    folder = config.folders[0]
    assert load_index(tmp_path, folder) is None
    update_index(folder, roots, tmp_path)
    moved = folder.model_copy(update={"folder": "height:dted"})
    assert load_index(tmp_path, moved) is None
    data = json.loads(index_path(tmp_path, folder).read_text())
    index_path(tmp_path, folder).write_text(json.dumps({**data, "format": 99}))
    assert load_index(tmp_path, folder) is None


def test_missing_folder_is_an_error(share: tuple[StorageRoots, HeightConfig]) -> None:
    roots, _ = share
    with pytest.raises(FileNotFoundError, match="not a folder"):
        index_folder(HeightFolder(name="x", folder="height:nothing", datum="egm96"), roots)
    with pytest.raises(StorageError):
        index_folder(HeightFolder(name="x", folder="other:dem", datum="egm96"), roots)


def test_folder_symlinks_are_not_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    _tif(outside / "t.tif", 34.0, 32.0, 10, 0.1, 1.0)
    (tmp_path / "share" / "dem").mkdir(parents=True)
    try:
        (tmp_path / "share" / "dem" / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic links here")
    roots = StorageRoots({"height": tmp_path / "share"})
    index = index_folder(HeightFolder(name="x", folder="height:dem", datum="egm96"), roots)
    assert index.tiles == ()


def test_plan_orders_sources_and_reports_coverage(
    share: tuple[StorageRoots, HeightConfig],
) -> None:
    roots, config = share
    plan = plan_heights(config, _indexes(roots, config), (34.5, 31.2, 36.5, 31.8))
    assert [s.name for s in plan.sources] == ["glo30", "dted"]
    glo, dted = plan.sources
    assert glo.geoid == "height:geoid/egm08.tif"
    assert dted.geoid == "height:geoid/egm96.tif"
    assert glo.covered == pytest.approx(0.75, abs=0.01)
    assert dted.covered == pytest.approx(1.0)
    assert plan.complete
    assert plan.gaps == ()


def test_plan_reports_gaps_before_a_job(share: tuple[StorageRoots, HeightConfig]) -> None:
    roots, config = share
    only_glo = config.model_copy(update={"folders": config.folders[:1]})
    plan = plan_heights(only_glo, _indexes(roots, only_glo), (35.5, 31.5, 36.5, 32.5))
    assert not plan.complete
    assert plan.covered == pytest.approx(0.25, abs=0.01)
    # Two boxes: north of 32 N across the area, and 36-36.5 E south of it.
    assert len(plan.gaps) == 2
    north, east = plan.gaps
    assert north == pytest.approx((35.5, 32.0, 36.5, 32.5), abs=1e-3)
    assert east == pytest.approx((36.0, 31.5, 36.5, 32.0), abs=1e-3)
    body = plan.to_json()
    assert body["complete"] is False
    assert len(body["gaps"]) == 2  # type: ignore[arg-type]


def test_plan_with_no_tiles(share: tuple[StorageRoots, HeightConfig]) -> None:
    roots, config = share
    plan = plan_heights(config, _indexes(roots, config), (10.0, 10.0, 10.5, 10.5))
    assert plan.sources == ()
    assert plan.covered == 0.0
    assert plan.gaps == ((10.0, 10.0, 10.5, 10.5),)


def test_gap_list_is_capped() -> None:
    folder = HeightFolder(name="a", folder="height:a", datum="ellipsoid")
    from georeg.connectors.height import Tile  # noqa: PLC0415

    # A checkerboard of 0.1-degree tiles leaves 50 separate holes over 1 x 1 degree.
    tiles = tuple(
        Tile(f"height:a/{i}_{j}.tif", 1, 1, (i / 10, j / 10, (i + 1) / 10, (j + 1) / 10), 0.01)
        for i in range(10) for j in range(10) if (i + j) % 2 == 0
    )  # fmt: skip
    config = HeightConfig(folders=(folder,))
    plan = plan_heights(config, {"a": FolderIndex("height:a", tiles, ())}, (0.0, 0.0, 1.0, 1.0))
    assert plan.covered == pytest.approx(0.5)
    assert len(plan.gaps) == MAX_GAPS


def test_plan_needs_every_index(share: tuple[StorageRoots, HeightConfig]) -> None:
    roots, config = share
    indexes = _indexes(roots, config)
    del indexes["dted"]
    with pytest.raises(ValueError, match="dted has no index"):
        plan_heights(config, indexes, (34.5, 31.2, 35.5, 31.8))


@pytest.mark.parametrize("bounds", [(35.0, 31.0, 34.0, 32.0), (35.0, 31.0, 36.0, 95.0),
                                    (float("nan"), 31.0, 36.0, 32.0)])  # fmt: skip
def test_plan_checks_bounds(
    share: tuple[StorageRoots, HeightConfig], bounds: tuple[float, float, float, float]
) -> None:
    roots, config = share
    with pytest.raises(ValueError, match=r"bounds|expected"):
        plan_heights(config, _indexes(roots, config), bounds)


def test_plan_feeds_the_height_service(share: tuple[StorageRoots, HeightConfig]) -> None:
    roots, config = share
    box = (34.5, 31.2, 36.5, 31.8)
    plan = plan_heights(config, _indexes(roots, config), box)
    hs = HeightService.from_sources(plan.height_sources(roots), box)
    assert hs.sources == ("glo30", "dted")
    h = hs.heights([34.7, 35.5, 36.3], [31.5, 31.5, 31.5])
    np.testing.assert_allclose(h, [100 + 20, 110 + 20, 236 + 18], atol=1e-3)
    assert hs.source is not None
    assert NO_SOURCE not in hs.source[1:-1, 1:-1]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"folders": []}, "at least 1"),
        ({"folders": [{"name": "a", "folder": "h:a", "datum": "egm96"}]}, "no geoid grid"),
        ({"folders": [{"name": "a", "folder": "h:a", "datum": "ellipsoid"}] * 2}, "repeat"),
        ({"folders": [{"name": "A b", "folder": "h:a", "datum": "ellipsoid"}]}, "pattern"),
        ({"folders": [{"name": "a", "folder": "h:../a", "datum": "ellipsoid"}]}, "allowed"),
        ({"folders": [{"name": "a", "folder": "h:a", "datum": "navd88"}]}, "datum"),
    ],
)
def test_config_is_checked(body: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        HeightConfig.model_validate(body)


def test_cli_index_and_plan(
    share: tuple[StorageRoots, HeightConfig], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from georeg.cli import main  # noqa: PLC0415

    roots, config = share
    cfg = tmp_path / "heights.json"
    cfg.write_text(config.model_dump_json())
    common = [str(cfg), "--root", f"height={roots.folder('height')}", "--cache",
              str(tmp_path / "cache")]  # fmt: skip
    assert main(["height", "index", *common]) == 0
    indexed = json.loads(capsys.readouterr().out)
    assert [(f["name"], f["tiles"], len(f["problems"])) for f in indexed] == [
        ("glo30", 2, 2), ("dted", 3, 0),
    ]  # fmt: skip
    assert main(["height", "plan", *common, "--box", "34.5,31.2,36.5,31.8"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [s["name"] for s in plan["sources"]] == ["glo30", "dted"]
    assert main(["height", "plan", *common, "--box", "36.5,31.5,37.5,32.5"]) == 3
    assert json.loads(capsys.readouterr().out)["complete"] is False
    assert main(["height", "plan", *common, "--box", "1,2,3"]) == 1
    assert "four numbers" in capsys.readouterr().err


def test_bad_names_and_flipped_grids_are_problems(tmp_path: Path) -> None:
    root = tmp_path / "share"
    _tif(root / "dem" / "ok.tif", 34.0, 32.0, 10, 0.1, 1.0)
    # A folder name ending in "." cannot be a stored path; Windows drops the dot itself.
    bad_name = sys.platform != "win32"
    if bad_name:
        _tif(root / "dem" / "bad." / "t.tif", 34.0, 32.0, 10, 0.1, 1.0)
    south_up = root / "dem" / "south_up.tif"
    with rasterio.open(south_up, "w", driver="GTiff", width=10, height=10, count=1,
                       dtype="float32", crs="EPSG:4326",
                       transform=rasterio.Affine(0.1, 0, 34.0, 0, 0.1, 31.0)) as dst:  # fmt: skip
        dst.write(np.zeros((1, 10, 10), np.float32))
    roots = StorageRoots({"height": root})
    index = index_folder(HeightFolder(name="x", folder="height:dem", datum="egm96"), roots)
    assert [t.path for t in index.tiles] == ["height:dem/ok.tif"]
    problems = dict(index.problems)
    assert "north-up" in problems["height:dem/south_up.tif"]
    if bad_name:
        assert "not allowed" in problems["height:dem/bad./t.tif"]


def test_damaged_index_is_rebuilt(share: tuple[StorageRoots, HeightConfig], tmp_path: Path) -> None:
    roots, config = share
    folder = config.folders[0]
    update_index(folder, roots, tmp_path)
    index_path(tmp_path, folder).write_text('{"format": 1, "folder"')
    assert load_index(tmp_path, folder) is None
    index_path(tmp_path, folder).write_text('{"format": 1, "folder": "height:glo30"}')
    assert load_index(tmp_path, folder) is None
    assert len(update_index(folder, roots, tmp_path).tiles) == 2


def test_unreadable_subfolder_is_a_problem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "share"
    _tif(root / "dem" / "t.tif", 34.0, 32.0, 10, 0.1, 1.0)
    walk = os.walk

    def walk_with_a_locked_folder(top: Path, onerror: object = None) -> object:
        err = PermissionError(13, "Permission denied", str(Path(top, "locked")))
        onerror(err)  # type: ignore[operator]
        return walk(top)

    monkeypatch.setattr("georeg.connectors.height.os.walk", walk_with_a_locked_folder)
    roots = StorageRoots({"height": root})
    index = index_folder(HeightFolder(name="x", folder="height:dem", datum="egm96"), roots)
    assert [t.path for t in index.tiles] == ["height:dem/t.tif"]
    assert index.problems == (("height:dem/locked", "Permission denied"),)


def test_only_geotiff_and_dted_are_read(tmp_path: Path) -> None:
    root = tmp_path / "share"
    real = _tif(root / "dem" / "real.tif", 34.0, 32.0, 10, 0.1, 1.0)
    rasterio.shutil.copy(real, root / "dem" / "disguised.tif", driver="VRT")
    roots = StorageRoots({"height": root})
    index = index_folder(HeightFolder(name="x", folder="height:dem", datum="egm96"), roots)
    assert [t.path for t in index.tiles] == ["height:dem/real.tif"]
    assert [p for p, _ in index.problems] == ["height:dem/disguised.tif"]
