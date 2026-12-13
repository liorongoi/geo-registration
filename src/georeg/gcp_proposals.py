"""Library points proposed in a new image (Lior, 12 Dec: a GCP library per area).

The library's points that fall in an image's footprint, each with where the image's own
(vendor) RPC puts it. The vendor RPC is off by its CE90, so the operator confirms each
point by placing it on the image: in the review screen (Phase 3), or now in the CSV that
:func:`proposals_csv` writes, which :func:`georeg.gcp.read_gcps` reads back once the
lines and samples are corrected.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from georeg.gcp import ID_LENGTH
from georeg.gcp_library import Box, GcpLibrary, Kept
from georeg.geometry.rpc import RpcModel
from georeg.parsers.rpc import open_image, read_rpc

#: The columns of a GCP file (georeg.gcp), in the order written.
CSV_COLUMNS = ("id", "image", "line", "sample", "lon", "lat", "height", "source",
               "accuracy_m", "use", "source_name")  # fmt: skip


@dataclass(frozen=True, slots=True)
class Proposal:
    """A library point and where the image's RPC puts it. ``height`` is the point's own, or
    the RPC's mean height where the library has none (``own_height`` False): the operator's
    placing corrects either."""

    kept: Kept
    line: float
    sample: float
    height: float
    own_height: bool


def propose(kept: Sequence[Kept], model: RpcModel, size: tuple[int, int]) -> list[Proposal]:
    """The points of ``kept`` that ``model`` puts inside an image of ``size`` (rows,
    columns), at a height in the RPC's range, in the order given."""
    if not kept:
        return []
    lon = np.array([k.point.lon for k in kept])
    lat = np.array([k.point.lat for k in kept])
    own = np.array([k.point.height is not None for k in kept])
    h = np.array([model.height_off if k.point.height is None else k.point.height
                  for k in kept])  # fmt: skip
    line, samp = model.ground_to_image(lon, lat, h)
    rows, cols = size
    # Outside its height range the RPC is not valid, and the footprint searched is not wide
    # enough for such a point: a mountain top over an image of the plain below.
    inside = np.abs(h - model.height_off) <= model.height_scale
    inside &= np.isfinite(line) & np.isfinite(samp)
    inside &= (line >= -0.5) & (line <= rows - 0.5) & (samp >= -0.5) & (samp <= cols - 0.5)
    return [Proposal(kept[i], float(line[i]), float(samp[i]), float(h[i]), bool(own[i]))
            for i in np.flatnonzero(inside).tolist()]  # fmt: skip


def footprint_box(model: RpcModel, size: tuple[int, int]) -> Box:
    """The (W, S, E, N) box the image can see over its RPC's height range: the corners and
    the centre at the lowest and highest height. ValueError if they do not project, or the
    box crosses the antimeridian."""
    top, left = -0.5, -0.5  # the outer edges of the edge pixels: all that propose keeps
    bottom, right = size[0] - 0.5, size[1] - 0.5
    heights = (model.height_off - model.height_scale, model.height_off + model.height_scale)
    line = np.tile([top, top, bottom, bottom, (top + bottom) / 2], 2)
    samp = np.tile([left, right, left, right, (left + right) / 2], 2)
    g = model.image_to_ground(line, samp, np.repeat(heights, 5))
    if not g.converged.all():
        raise ValueError("the image corners do not project to the ground")
    w, e = float(g.lon.min()), float(g.lon.max())
    if w < -180.0 or e > 180.0:
        raise ValueError("images across the antimeridian are not handled yet")
    return w, max(float(g.lat.min()), -90.0), e, min(float(g.lat.max()), 90.0)


def image_proposals(library: GcpLibrary, area: str, image: Path) -> list[Proposal]:
    """The points of ``area`` that fall in ``image``, by its own RPC.

    RpcFormatError (a ValueError) if the image has no usable RPC; ValueError if its corners
    do not project; rasterio's errors if it cannot be opened."""
    model = read_rpc(image)
    with open_image(image) as src:
        size = (src.height, src.width)
    return propose(library.points(area, footprint_box(model, size)), model, size)


def proposals_csv(proposals: Sequence[Proposal], image: str) -> str:
    """A GCP file (georeg.gcp) of ``proposals`` in ``image`` (a mission's image name, which
    IMAGE_NAME_PATTERN keeps from starting as a formula),
    every point a control point at its proposed place, to be corrected by the operator.
    A name that a spreadsheet would run as a formula is written, and so read back, with a
    leading quote."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    names = Counter(p.kept.point.name.strip() for p in proposals)
    for p in proposals:
        pt = p.kept.point
        # A point's id is its name (as read back: stripped, at most ID_LENGTH characters);
        # names an area holds twice take the library's id too (room left for _safe's quote).
        name = pt.name.strip()
        pid = name if names[name] == 1 else f"{name[: ID_LENGTH - len(p.kept.id) - 2]} {p.kept.id}"
        writer.writerow([_safe(pid)[:ID_LENGTH], image, f"{p.line:.2f}", f"{p.sample:.2f}",
                         repr(pt.lon), repr(pt.lat),
                         "" if pt.height is None else repr(pt.height), pt.source.value,
                         repr(pt.accuracy_m), "control", _safe(pt.source_name)])  # fmt: skip
    return out.getvalue()


def _safe(text: str) -> str:
    """``text`` as a spreadsheet shows it, not as a formula it would run."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text
