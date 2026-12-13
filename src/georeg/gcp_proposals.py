"""Library points proposed in a new image (Lior, 12 Dec: a GCP library per area).

The library's points that fall in an image's footprint, each with where the image's own
(vendor) RPC puts it. The vendor RPC is off by its CE90, so the operator confirms each
point by placing it on the image: in the review screen (Phase 3), or now in the CSV that
:func:`proposals_csv` writes, which :func:`georeg.gcp.read_gcps` reads back once the
lines and samples are corrected.

A point the library keeps no height for is placed at the DEM's height there (Lior, 13 Dec),
so a DEM must be given when the image sees such a point.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from georeg.gcp import COLUMNS, ID_LENGTH
from georeg.gcp_library import Box, GcpLibrary, Kept
from georeg.geometry.height import HeightService
from georeg.geometry.rpc import RpcModel, corners_to_ground
from georeg.parsers.rpc import open_image, read_rpc


@dataclass(frozen=True, slots=True)
class Proposal:
    """A library point and where the image's RPC puts it, at ``height``: the point's own, or
    the DEM's where the library has none."""

    kept: Kept
    line: float
    sample: float
    height: float

    @property
    def own_height(self) -> bool:
        return self.kept.point.height is not None


class NeedsDemError(ValueError):
    """The image sees library points with no height, and no DEM was given."""


def propose(
    kept: Sequence[Kept], model: RpcModel, size: tuple[int, int],
    heights: HeightService | None = None,
) -> list[Proposal]:  # fmt: skip
    """The points of ``kept`` that ``model`` puts inside an image of ``size`` (rows,
    columns), at a height in the RPC's range, in the order given. A point with no height
    takes the DEM's from ``heights`` (left out where the DEM has none); NeedsDemError if
    there is such a point and no ``heights``."""
    if not kept:
        return []
    lon, lat, h = np.array([(k.point.lon, k.point.lat, np.nan if k.point.height is None
                             else k.point.height) for k in kept]).T  # fmt: skip
    if (gap := np.isnan(h)).any():
        if heights is None:
            raise NeedsDemError(f"{int(gap.sum())} library points here have no height: "
                                "give the DEM")  # fmt: skip
        h[gap] = heights.heights(lon[gap], lat[gap])
    line, samp = model.ground_to_image(lon, lat, h)
    rows, cols = size
    # Outside its height range the RPC is not valid, and the footprint searched is not wide
    # enough for such a point: a mountain top over an image of the plain below.
    with np.errstate(invalid="ignore"):
        inside = np.abs(h - model.height_off) <= model.height_scale
    inside &= np.isfinite(line) & np.isfinite(samp)
    inside &= (line >= -0.5) & (line <= rows - 0.5) & (samp >= -0.5) & (samp <= cols - 0.5)
    return [Proposal(kept[i], float(line[i]), float(samp[i]), float(h[i]))
            for i in np.flatnonzero(inside).tolist()]  # fmt: skip


def footprint_box(model: RpcModel, size: tuple[int, int]) -> Box:
    """The (W, S, E, N) box the image can see over its RPC's height range: the corners and
    the centre at the lowest and highest height. ValueError if they do not project, or the
    box crosses the antimeridian."""
    heights = (model.height_off - model.height_scale, model.height_off + model.height_scale)
    lon, lat = corners_to_ground(model, size, heights, edges=True)  # all that propose keeps
    w, e = float(lon.min()), float(lon.max())
    if w < -180.0 or e > 180.0:
        raise ValueError("images across the antimeridian are not handled yet")
    return w, max(float(lat.min()), -90.0), e, min(float(lat.max()), 90.0)


def image_proposals(
    library: GcpLibrary, area: str, image: Path,
    dem: Sequence[Path] = (), geoid: Path | None = None,
) -> list[Proposal]:  # fmt: skip
    """The points of ``area`` that fall in ``image``, by its own RPC; the DEM tiles ``dem``
    (with ``geoid`` if their heights are above it) give the heights the library lacks.

    RpcFormatError (a ValueError) if the image has no usable RPC; NeedsDemError (a
    ValueError) if the DEM is needed and not given; ValueError if its corners do not
    project; rasterio's errors if a file cannot be opened."""
    with open_image(image) as src:
        model, size = read_rpc(image, src), (src.height, src.width)
    box = footprint_box(model, size)
    kept = library.points(area, box)
    heights = None
    if dem and any(k.point.height is None for k in kept):  # read only when needed
        heights = HeightService.from_files(dem, geoid, box)
    return propose(kept, model, size, heights)


def proposals_csv(proposals: Sequence[Proposal], image: str) -> str:
    """A GCP file (georeg.gcp) of ``proposals`` in ``image`` (a mission's image name, which
    IMAGE_NAME_PATTERN keeps from starting as a formula),
    every point a control point at its proposed place, to be corrected by the operator.
    A name that a spreadsheet would run as a formula is written, and so read back, with a
    leading quote."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    names = [p.kept.point.name.strip() for p in proposals]  # as read back
    twice = {n for n, c in Counter(names).items() if c > 1}
    for p, name in zip(proposals, names, strict=True):
        pt = p.kept.point
        # A point's id is its name; names an area holds twice take the library's id too,
        # cut so the id, quoted by _safe, fits the ID_LENGTH that the file is read with.
        pid = f"{name[: ID_LENGTH - len(p.kept.id) - 2]} {p.kept.id}" if name in twice else name
        writer.writerow([_safe(pid)[:ID_LENGTH], image, f"{p.line:.2f}", f"{p.sample:.2f}",
                         repr(pt.lon), repr(pt.lat),
                         "" if pt.height is None else repr(pt.height), pt.source.value,
                         repr(pt.accuracy_m), "control", _safe(pt.source_name)])  # fmt: skip
    return out.getvalue()


def _safe(text: str) -> str:
    """``text`` as a spreadsheet shows it, not as a formula it would run."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text
