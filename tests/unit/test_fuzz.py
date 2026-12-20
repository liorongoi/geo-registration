"""The fuzz targets (tools/fuzz.py): every seed parses, every fixed crash stays fixed, and
a short random run finds nothing on every PR. The long runs are nightly (fuzz.yml)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from rasterio.errors import RasterioIOError

from georeg.parsers import raster as raster_parsers
from georeg.parsers import rpc as rpc_parsers


def _tool() -> ModuleType:
    path = Path(__file__).parents[2] / "tools" / "fuzz.py"
    spec = importlib.util.spec_from_file_location("georeg_fuzz", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


fuzz = _tool()
NAMES = sorted(fuzz.TARGETS)
REGRESSIONS = sorted((p.parent.name, p) for p in fuzz.REGRESSIONS.glob("*/*") if p.is_file())


@pytest.mark.parametrize("name", NAMES)
def test_every_seed_is_taken(name: str) -> None:
    """The seeds are files the app writes or reads: they must not be refused, or the
    fuzzer starts from nothing (a paging loop or a missing model is an answer, not a
    refusal, for the targets that end there)."""
    seeds = fuzz.seeds_of(name)
    assert seeds
    for seed in seeds:
        fuzz.check(name, seed)


@pytest.mark.parametrize(
    ("name", "path"), REGRESSIONS, ids=[f"{n}/{p.name}" for n, p in REGRESSIONS]
)
def test_fixed_crashes_stay_fixed(name: str, path: Path) -> None:
    fuzz.check(name, path.read_bytes())


def test_regressions_name_a_target() -> None:
    assert {n for n, _ in REGRESSIONS} <= set(NAMES)


@pytest.mark.parametrize("name", NAMES)
@settings(max_examples=60, deadline=None, derandomize=True,
          suppress_health_check=[HealthCheck.too_slow])  # fmt: skip
@given(data=st.data())
def test_random_and_mutated_input(name: str, data: st.DataObject) -> None:
    """Random bytes, and seeds with bytes flipped, cut and spliced: the same examples on
    every run (the exploring is the nightly run's)."""
    seeds = fuzz.seeds_of(name)
    seed = data.draw(st.sampled_from(seeds))
    how = data.draw(st.sampled_from(["random", "flip", "cut", "splice"]))
    if how == "random":
        blob = data.draw(st.binary(max_size=2048))
    elif how == "flip":
        blob = bytearray(seed)
        for _ in range(data.draw(st.integers(1, 8))):
            i = data.draw(st.integers(0, len(blob) - 1))
            blob[i] = data.draw(st.integers(0, 255))
        blob = bytes(blob)
    elif how == "cut":
        blob = seed[: data.draw(st.integers(0, len(seed)))]
    else:
        i = data.draw(st.integers(0, len(seed)))
        blob = seed[:i] + data.draw(st.binary(max_size=64)) + seed[i:]
    fuzz.check(name, blob)


def test_list(capsys: pytest.CaptureFixture[str]) -> None:
    assert fuzz.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert all(n in out for n in NAMES)


def test_an_image_gdal_cannot_describe_in_utf8_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Found by the gdal_open target (Dec 2026): rasterio decodes GDAL's error message as
    UTF-8, so a file whose message quotes its own bytes raised UnicodeDecodeError."""

    def undecodable(*args: object, **kwargs: object) -> None:
        raise UnicodeDecodeError("utf-8", b"\xf9", 0, 1, "invalid start byte")

    monkeypatch.setattr(raster_parsers.rasterio, "open", undecodable)
    with pytest.raises(RasterioIOError, match=r"image\.ntf: GDAL cannot open it"):
        rpc_parsers.open_image(tmp_path / "image.ntf")
