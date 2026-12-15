"""The per-image PDF report (SRS FR-OUT-007, FR-CHK-002, FR-CHK-003, FR-CHK-005).

One PDF per finished image, ``<image>_report.pdf`` beside its QA JSON, made from what the
run wrote: the QA JSON, the image as delivered, the corrected ``.RPB`` and the orthophoto.
It holds:

- the grade and its reasons, the key figures (CE90, how far the correction moved the
  image, tie and check points), the image's metadata and the job's provenance;
- the footprint and AOI over the orthophoto, with the close-ups marked;
- close-ups of a few places at the image's own resolution: checkerboards of the image
  against the orthophoto before (the supplier's RPC) and after (the corrected one), spread
  over the area where the check points (or tie points) are, where long straight edges
  cross the squares and the offset measured in the pictures agrees with the run;
- the correction as arrows (where the corrected RPC moves the image against the
  supplier's), the error left at each check point as arrows, and the predicted error over
  the image from the check points (Lior, 13 Dec): each place gets the error measured at
  its nearest check points, weighted by distance, never below the image's CE90, and no
  estimate far from any;
- the tie points: how many, how many the fit kept, their spread over the image, their
  residuals (summary and histogram) and a map of where they are;
- the QA, GCP and audit details and the last entries of the processing log.

The pictures are drawn with the review's own tiles (:mod:`georeg.coordinator.review`), so
the report shows what the review screen shows. A whole-area checkerboard is too small to
show a shift of a few metres, so the close-ups carry it (Lior, 13 Dec), with squares of
at least 30 m and four times the supplier's error, about four across.
"""

from __future__ import annotations

import functools
import io
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
from PIL import Image as PilImage
from PIL import ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from georeg.aoi import Aoi
from georeg.coordinator import review
from georeg.geometry.height import M_PER_DEG
from georeg.geometry.rpc import RpcModel, corners_to_ground
from georeg.parsers.rpc import open_image
from georeg.qa.report import atomic_write
from georeg.qa.verify import _parabola

#: The widest a picture is drawn, pixels.
PICTURE_PX: Final = 768
#: The margin around an AOI, as a part of its larger side.
AOI_MARGIN: Final = 0.2
#: The processing log's last entries the report lists.
LOG_LINES: Final = 40
#: Close-ups the report shows, and their side on the ground: the larger of
#: :data:`CLOSE_M` metres and :data:`CLOSE_PX` of the image's pixels.
CLOSE_UPS: Final = 4
#: Checkerboard squares across a close-up, about: few and large, so each holds a road or a
#: roof whose break at the borders shows (Lior, 13 Dec: ten metres was too small).
CLOSE_ACROSS: Final = 4
#: A close-up's squares: at least this many metres, and this many times the supplier's
#: error, so a shift is a step at the borders and not a whole square.
CLOSE_SQUARE_M: Final = 30.0
CLOSE_SQUARE_ERRORS: Final = 4.0
CLOSE_M: Final = 60.0
CLOSE_PX: Final = 200
#: Arrows across the image for the correction (a grid of this many on a side).
FIELD_N: Final = 7
#: How far from every check point, in check-point spacings, the predicted error has no
#: estimate.
NO_ESTIMATE: Final = 2.0
_MAX_ZOOM: Final = 20
#: The highest a picture is drawn on the page, points (an A4 frame is about 750).
PICTURE_MAX_H: Final = 150 * mm
#: What a missing value shows as.
NONE: Final = "\N{EN DASH}"
_R: Final = 6378137.0
_HALF: Final = math.pi * _R

Ring = Sequence[tuple[float, float]]  # lon, lat
Box = tuple[float, float, float, float]  # west, south, east, north (degrees)


def outer_rings(geometry: dict[str, Any]) -> list[Ring]:
    """The outer rings of a GeoJSON Polygon or MultiPolygon, lon/lat."""
    polygons = geometry["coordinates"]
    if geometry.get("type") == "Polygon":
        polygons = [polygons]
    return [[(float(x), float(y)) for x, y, *_ in poly[0]] for poly in polygons if poly]


def area_rings(geometry: dict[str, Any] | None) -> list[Ring]:
    """The outer rings (lon/lat) of an AOI's GeoJSON geometry; none for no AOI."""
    if geometry is None:
        return []
    return [ring for g in Aoi.from_geojson(geometry).geometries for ring in outer_rings(g)]


def _nice(x: float) -> float:
    """The largest of 1, 2 and 5 times a power of ten that is not above ``x``."""
    if not x > 0 or not math.isfinite(x):
        return 1.0
    p = 10.0 ** math.floor(math.log10(x))
    return next(m * p for m in (5, 2, 1) if m * p <= x * (1 + 1e-9))


def _merc(lon: float, lat: float) -> tuple[float, float]:
    x = math.radians(lon) * _R
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * _R
    return x, y


def _east_north(lon0: float, lat0: float, lon: Any, lat: Any) -> tuple[Any, Any]:
    """Metres east and north of (``lon0``, ``lat0``), locally flat."""
    return ((np.asarray(lon) - lon0) * M_PER_DEG * math.cos(math.radians(lat0)),
            (np.asarray(lat) - lat0) * M_PER_DEG)  # fmt: skip


@dataclass(frozen=True, slots=True)
class _View:
    """A Web Mercator window drawn at zoom ``z``: its west and north edges, metres, its
    pixel size, metres, and its size, pixels."""

    z: int
    west: float
    north: float
    px: float
    width: int
    height: int

    @classmethod
    def around(cls, box: Box) -> _View:
        """The view of a lon/lat box at the finest zoom that keeps it to
        :data:`PICTURE_PX` on its longer side."""
        w, s = _merc(box[0], box[1])
        e, n = _merc(box[2], box[3])
        span = max(e - w, n - s, 1.0)
        z = max(0, min(_MAX_ZOOM, math.floor(math.log2(PICTURE_PX * 2 * _HALF / (256 * span)))))
        px = 2 * _HALF / (256 << z)
        return cls(z, w, n, px, max(1, round((e - w) / px)), max(1, round((n - s) / px)))

    def pixel(self, lon: float, lat: float) -> tuple[float, float]:
        x, y = _merc(lon, lat)
        return (x - self.west) / self.px, (self.north - y) / self.px

    def lonlat(self, col: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The lon/lat of picture positions (columns, rows)."""
        x = self.west + col * self.px
        y = self.north - row * self.px
        return np.degrees(x / _R), np.degrees(2 * np.arctan(np.exp(y / _R)) - np.pi / 2)

    def ground_px(self) -> float:
        """Ground metres per picture pixel at the view's middle."""
        _, lat = self.lonlat(np.array([0.0]), np.array([self.height / 2]))
        return self.px * math.cos(math.radians(float(lat[0])))

    def ring(self, ring: Ring) -> list[tuple[float, float]]:
        return [self.pixel(*p) for p in ring]

    def draw(self, tile: Callable[[int, int, int], bytes | None]) -> np.ndarray:
        """The view's RGBA picture from ``tile(z, x, y)`` (PNG bytes, or None for none)."""
        size = 2 * _HALF / (1 << self.z)
        x0, y0 = math.floor((self.west + _HALF) / size), math.floor((_HALF - self.north) / size)
        x1 = math.floor((self.west + self.width * self.px + _HALF) / size)
        y1 = math.floor((_HALF - self.north + self.height * self.px) / size)
        canvas = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 4), np.uint8)
        for ty in range(y0, y1 + 1):
            for tx in range(x0, x1 + 1):
                if (got := tile(self.z, tx, ty)) is not None:
                    rgba = np.asarray(PilImage.open(io.BytesIO(got)).convert("RGBA"))
                    canvas[(ty - y0) * 256 : (ty - y0 + 1) * 256,
                           (tx - x0) * 256 : (tx - x0 + 1) * 256] = rgba  # fmt: skip
        c = round((self.west + _HALF) / self.px) - x0 * 256
        r = round((_HALF - self.north) / self.px) - y0 * 256
        return canvas[r : r + self.height, c : c + self.width]

    def checker(self, side_m: float, lat: float) -> np.ndarray:
        """True on the image's squares of a board of ``side_m`` ground metres laid on map
        multiples, as the viewer lays it, so the report and the screen agree."""
        side = side_m / math.cos(math.radians(lat))  # ground metres to Mercator metres
        cols = np.floor((self.west + (np.arange(self.width) + 0.5) * self.px) / side)
        rows = np.floor((self.north - (np.arange(self.height) + 0.5) * self.px) / side)
        board: np.ndarray = ((rows[:, None] + cols[None, :]) % 2) == 0
        return board


def _over(top: np.ndarray, base: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
    """``top`` over ``base`` where ``top`` has data (and ``where``), on white."""
    out = np.full((*base.shape[:2], 3), 255, np.uint8)
    has = base[..., 3] > 0
    out[has] = base[has, :3]
    put = top[..., 3] > 0
    if where is not None:
        put &= where
    out[put] = top[put, :3]
    return out


def _edges(rgba: np.ndarray) -> np.ndarray:
    """True on the picture's edges (Canny, thresholds from its median), two pixels wide."""
    grey = cv2.GaussianBlur(_grey(rgba).astype(np.uint8), (5, 5), 0)
    med = float(np.median(grey[rgba[..., 3] > 0])) if (rgba[..., 3] > 0).any() else 128.0
    edges = cv2.Canny(grey, max(10.0, 0.5 * med), max(30.0, 1.0 * med))
    edges[rgba[..., 3] == 0] = 0
    out: np.ndarray = cv2.dilate(edges, np.ones((2, 2), np.uint8)) > 0
    return out


#: The least share of a close-up's pixels on edges, in the orthophoto and in the image.
MIN_EDGES: Final = 0.02


#: The shortest straight edge that counts towards a close-up's place, metres.
LINE_M: Final = 20.0


def _lines_m(edges: np.ndarray, gp: float) -> float:
    """How much long straight edge the picture has: the sum of the squares of the lengths
    (metres) of its straight edges at least LINE_M long, so a track or road that crosses
    several squares outweighs many short roof edges."""
    lines = cv2.HoughLinesP(edges.astype(np.uint8) * 255, 1, math.pi / 180, 30,
                            minLineLength=LINE_M / gp, maxLineGap=2.0 / gp)  # fmt: skip
    if lines is None:
        return 0.0
    x0, y0, x1, y1 = lines.reshape(-1, 4).T.astype(np.float64)
    return float(((np.hypot(x1 - x0, y1 - y0) * gp) ** 2).sum())


def _edge_share(edges: np.ndarray, rgba: np.ndarray) -> float:
    """The share of the picture's drawn pixels on ``edges``."""
    drawn = rgba[..., 3] > 0
    return float(edges[drawn].mean()) if drawn.any() else 0.0


def _matched(ortho: np.ndarray, image: np.ndarray) -> np.ndarray:
    """``ortho`` with the look of ``image``: grey if it is, each band's mean and spread
    matched to it where both have data, so a checkerboard's borders show only an offset,
    not a change of colour or contrast."""
    out = ortho.copy()
    both = (ortho[..., 3] > 0) & (image[..., 3] > 0)
    if not both.any():
        return out
    rgb = ortho[..., :3].astype(np.float32)
    img = image[..., :3].astype(np.float32)
    if (np.ptp(img[both], axis=1) == 0).all():  # a grey image: a grey orthophoto
        rgb = np.repeat(rgb @ np.array([[0.299], [0.587], [0.114]], np.float32), 3, axis=2)
    for b in range(3):
        o, i = rgb[..., b][both], img[..., b][both]
        rgb[..., b] = (rgb[..., b] - o.mean()) * (i.std() / max(float(o.std()), 1e-3)) + i.mean()
    out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return out


def _grey(rgba: np.ndarray) -> np.ndarray:
    grey: np.ndarray = cv2.cvtColor(np.ascontiguousarray(rgba[..., :3]),
                                    cv2.COLOR_RGB2GRAY).astype(np.float32)  # fmt: skip
    return grey


def _sharpness(rgba: np.ndarray) -> float:
    """How sharp the picture is where it has data: its mean Laplacian against its spread."""
    has = rgba[..., 3] > 0
    if not has.any():
        return 0.0
    grey = _grey(rgba)
    return float(np.abs(cv2.Laplacian(grey, cv2.CV_32F))[has].mean() / (grey[has].std() + 1))


def _blurred(rgba: np.ndarray, sigma: float) -> np.ndarray:
    """``rgba`` with a Gaussian blur of ``sigma`` pixels (none for 0)."""
    if sigma <= 0:
        return rgba
    out = rgba.copy()
    out[..., :3] = cv2.GaussianBlur(np.ascontiguousarray(rgba[..., :3]), (0, 0), sigma)
    return out


#: The blurs tried to bring an image down to its orthophoto's sharpness, pixels.
_SIGMAS: Final = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def _soft_as(image: np.ndarray, ortho: np.ndarray) -> float:
    """The least blur that makes ``image`` no sharper than ``ortho``: drawn at the image's
    resolution against a coarser orthophoto, every square border would otherwise jump in
    sharpness whatever the alignment."""
    target = _sharpness(ortho)
    return next((sg for sg in _SIGMAS if _sharpness(_blurred(image, sg)) <= target),
                _SIGMAS[-1])  # fmt: skip


#: The ground resolution and the smoothing, metres, at which a close-up's offset is
#: measured: both pictures near the orthophoto's own (about 2 m for a web basemap), so a
#: sharp image against a soft orthophoto still correlates.
_MEASURE_M: Final = 1.0
_SMOOTH_M: Final = 1.5
#: The farthest offset looked for, metres (more if the supplier's error is larger), and
#: the least normalised correlation that counts as found.
_SEARCH_M: Final = 25.0
_MIN_NCC: Final = 0.25
#: How far, metres, a close-up's measured offsets may stray from what the run says (the
#: supplier's error before, the nearest check point's after) before the place is
#: taken for a false match; before, also half the supplier's error.
_AGREE_M: Final = 3.0


def _offset(image: np.ndarray, ortho: np.ndarray, gp: float,
            search_m: float = _SEARCH_M) -> tuple[float, float] | None:  # fmt: skip
    """Where ``image`` sits against ``ortho`` (east and north, metres; ``gp`` metres a
    pixel), by normalised cross-correlation of the two drawings resampled and smoothed
    alike: the image's middle searched for in the orthophoto. A check, independent of the
    run, that a close-up shows what the QA says. None where it cannot tell."""
    both = (image[..., 3] > 0) & (ortho[..., 3] > 0)
    if both.mean() < 0.5:
        return None
    scale = min(1.0, gp / _MEASURE_M)
    size = (max(8, round(both.shape[1] * scale)), max(8, round(both.shape[0] * scale)))
    m_px = gp * both.shape[1] / size[0]
    reach = round(search_m / m_px)
    if min(size) <= 2 * reach + 8:
        return None
    mask = cv2.resize(both.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    ortho_g, image_g = (_smoothed(p, size, _SMOOTH_M / m_px, mask) for p in (ortho, image))
    found = cv2.matchTemplate(ortho_g, image_g[reach:-reach, reach:-reach],
                              cv2.TM_CCOEFF_NORMED)  # fmt: skip
    _, peak, _, (x, y) = cv2.minMaxLoc(found)
    if not peak >= _MIN_NCC or not (0 < x < found.shape[1] - 1 and 0 < y < found.shape[0] - 1):
        return None  # no peak, or one cut off at the search's edge
    fx = x + _parabola(*map(float, found[y, x - 1 : x + 2]))
    fy = y + _parabola(*map(float, found[y - 1 : y + 2, x]))
    # the image's (reach, reach) shows the orthophoto's (fx, fy): the image sits that far
    # the other way
    return (reach - fx) * m_px, (fy - reach) * m_px


def _smoothed(rgba: np.ndarray, size: tuple[int, int], sigma: float,
              mask: np.ndarray) -> np.ndarray:  # fmt: skip
    g = cv2.GaussianBlur(cv2.resize(_grey(rgba), size, interpolation=cv2.INTER_AREA),
                         (0, 0), sigma)  # fmt: skip
    g[~mask] = g[mask].mean()
    return g


def _bordered(rgb: np.ndarray, board: np.ndarray) -> np.ndarray:
    """``rgb`` with a thin light line on the ``board``'s square borders, for the eye to
    follow to the steps."""
    border = np.zeros_like(board)
    border[1:] |= board[1:] != board[:-1]
    border[:, 1:] |= board[:, 1:] != board[:, :-1]
    out = rgb.copy()
    out[border] = (rgb[border] * 0.4 + 255 * 0.6).astype(np.uint8)
    return out


def _faded(rgba: np.ndarray) -> np.ndarray:
    """``rgba`` in light grey on white: a quiet background for arrows and points."""
    grey = rgba[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    out = np.where(rgba[..., 3] > 0, 150 + grey * 0.4, 255).astype(np.uint8)
    return np.repeat(out[..., None], 3, axis=2)


# --------------------------------------------------------------------------- pictures

Colour = colors.Color
Arrow = tuple[float, float, float, float, Colour]  # from x, y to x + dx, y + dy (pixels)


@dataclass(slots=True)
class _Marks:
    """What a picture carries over it, in its own pixels."""

    rings: list[tuple[list[tuple[float, float]], Colour]] = field(default_factory=list)
    boxes: list[tuple[float, float, float, float, str]] = field(default_factory=list)
    dots: list[tuple[float, float, Colour]] = field(default_factory=list)
    crosses: list[tuple[float, float, Colour]] = field(default_factory=list)
    arrows: list[Arrow] = field(default_factory=list)
    #: Ground metres per pixel: a scale bar and a north arrow.
    ground_px: float | None = None
    #: An arrow key: its length in pixels, what it stands for and its colour.
    key: tuple[float, str, Colour] | None = None


def _arrow(c: Canvas, start: tuple[float, float], end: tuple[float, float], colour: Colour) -> None:
    """An arrow from ``start`` to ``end``, points, edged to stand out: white round a dark
    colour, black round a light one."""
    (x0, y0), (x1, y1) = start, end
    light = 0.299 * colour.red + 0.587 * colour.green + 0.114 * colour.blue > 0.6
    edge = colors.black if light else colors.white
    dx, dy = x1 - x0, y1 - y0
    n = math.hypot(dx, dy)
    if n < 1.5:  # too short to show a direction
        c.setFillColor(colour)
        c.circle(x0, y0, 1.1, stroke=0, fill=1)
        return
    head = min(4.5, n * 0.5)
    ux, uy = dx / n, dy / n
    bx, by = x1 - ux * head, y1 - uy * head
    for width, col in ((2.8, edge), (1.4, colour)):
        c.setStrokeColor(col)
        c.setLineWidth(width)
        c.line(x0, y0, bx, by)
    c.setFillColor(colour)
    c.setStrokeColor(edge)
    c.setLineWidth(0.5)
    p = c.beginPath()
    p.moveTo(x1, y1)
    p.lineTo(bx - uy * head * 0.45, by + ux * head * 0.45)
    p.lineTo(bx + uy * head * 0.45, by - ux * head * 0.45)
    p.close()
    c.drawPath(p, stroke=1, fill=1)


def _patch(c: Canvas, x: float, y: float, w: float, h: float) -> None:
    """A white patch behind a mark, so it reads over any picture."""
    c.setFillColor(colors.white)
    c.setFillAlpha(0.85)
    c.rect(x, y, w, h, stroke=0, fill=1)
    c.setFillAlpha(1)


def _label(c: Canvas, x: float, y: float, text: str, size: float = 7) -> None:
    """``text`` on a white patch, its lower-left corner at (x, y)."""
    w = c.stringWidth(text, "Helvetica-Bold", size)
    _patch(c, x - 1.5, y - 1.5, w + 3, size + 2)
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", size)
    c.drawString(x, y + 0.5, text)


def _distance(m: float) -> str:
    return f"{m / 1000:g} km" if m >= 1000 else f"{m:g} m"


class _Picture(Flowable):
    """A picture with marks drawn over it, ``width`` wide at most and ``max_h`` high at
    most: a tall footprint fits the page."""

    def __init__(self, rgb: np.ndarray, width: float, marks: _Marks | None = None,
                 caption: str = "", max_h: float = PICTURE_MAX_H) -> None:  # fmt: skip
        super().__init__()
        self.image = ImageReader(PilImage.fromarray(rgb))
        self.scale = min(width / rgb.shape[1], max_h / rgb.shape[0])
        self.w = rgb.shape[1] * self.scale
        self.h = rgb.shape[0] * self.scale
        self.marks = marks or _Marks()
        self.caption = caption

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:  # noqa: N803
        return self.w, self.h + (12 if self.caption else 0)

    def _pt(self, x: float, y: float) -> tuple[float, float]:
        return x * self.scale, self.h - y * self.scale

    def draw(self) -> None:
        c, m = self.canv, self.marks
        c.drawImage(self.image, 0, 0, self.w, self.h)
        c.saveState()
        clip = c.beginPath()
        clip.rect(0, 0, self.w, self.h)
        c.clipPath(clip, stroke=0, fill=0)
        for ring, colour in m.rings:
            if len(ring) < 2:
                continue
            c.setStrokeColor(colour)
            c.setLineWidth(1.5)
            path = c.beginPath()
            for k, (x, y) in enumerate(ring):
                px, py = self._pt(x, y)
                path.lineTo(px, py) if k else path.moveTo(px, py)
            path.close()
            c.drawPath(path, stroke=1, fill=0)
        for x0, y0, x1, y1, _ in m.boxes:
            (a, b), (d, e) = self._pt(x0, y0), self._pt(x1, y1)
            for width, col in ((2.5, colors.white), (1.2, colors.black)):
                c.setStrokeColor(col)
                c.setLineWidth(width)
                c.rect(min(a, d), min(b, e), abs(d - a), abs(e - b), stroke=1, fill=0)
        for x, y, colour in m.dots:
            c.setFillColor(colour)
            c.circle(*self._pt(x, y), 1.4, stroke=0, fill=1)
        c.setLineWidth(1)
        for x, y, colour in m.crosses:
            px, py = self._pt(x, y)
            c.setStrokeColor(colour)
            c.line(px - 2.2, py - 2.2, px + 2.2, py + 2.2)
            c.line(px - 2.2, py + 2.2, px + 2.2, py - 2.2)
        for x, y, dx, dy, colour in m.arrows:
            _arrow(c, self._pt(x, y), self._pt(x + dx, y + dy), colour)
        c.restoreState()
        c.setStrokeColor(colors.black)
        c.setLineWidth(0.5)
        c.rect(0, 0, self.w, self.h, stroke=1, fill=0)
        if m.ground_px:
            self._scale_bar(m.ground_px / self.scale)
            self._north()
        for x0, y0, x1, y1, text in m.boxes:  # last, over the scale bar and north arrow
            (a, b), (d, e) = self._pt(x0, y0), self._pt(x1, y1)
            x = min(max(min(a, d) + 3, 2), self.w - 12)
            y = min(max(max(b, e) - 12, 2), self.h - 12)
            _label(c, x, y, text, size=9)
        if m.key:
            length, text, colour = m.key
            n = length * self.scale
            x = self.w - 6 - c.stringWidth(text, "Helvetica-Bold", 7)
            _patch(c, x - n - 11, 3.5, n + 8, 10)
            _arrow(c, (x - n - 8, 8.5), (x - 8, 8.5), colour)  # clear of the label
            _label(c, x, 5, text)
        if self.caption:
            c.setFont("Helvetica-Bold", 8)
            c.setFillColor(colors.black)
            c.drawString(0, self.h + 3, self.caption)

    def _scale_bar(self, m_per_pt: float) -> None:
        c = self.canv
        metres = _nice(self.w * m_per_pt / 5)
        n = metres / m_per_pt
        text = _distance(metres)
        x, y = 6.0, 6.0
        _patch(c, x - 3, y - 3, n + 9 + c.stringWidth(text, "Helvetica", 6.5), 9)
        c.setStrokeColor(colors.black)
        c.setLineWidth(0.5)
        c.setFillColor(colors.black)
        c.rect(x, y, n / 2, 3, stroke=1, fill=1)
        c.setFillColor(colors.white)
        c.rect(x + n / 2, y, n / 2, 3, stroke=1, fill=1)
        c.setFillColor(colors.black)
        c.setFont("Helvetica", 6.5)
        c.drawString(x + n + 3, y - 0.5, text)

    def _north(self) -> None:
        c = self.canv
        x, y = self.w - 11, self.h - 20
        _patch(c, x - 6, y - 3, 12, 20)
        c.setFillColor(colors.black)
        p = c.beginPath()
        p.moveTo(x, y + 15)
        p.lineTo(x - 4, y + 6)
        p.lineTo(x + 4, y + 6)
        p.close()
        c.drawPath(p, stroke=0, fill=1)
        c.setFont("Helvetica-Bold", 6.5)
        c.drawCentredString(x, y - 1, "N")


class _Bars(Flowable):
    """A histogram: ``counts`` in bins between ``edges``, ``width`` by ``height``."""

    def __init__(self, counts: Sequence[int], edges: Sequence[float], width: float,
                 height: float, title: str) -> None:  # fmt: skip
        super().__init__()
        self.counts, self.edges = list(counts), list(edges)
        self.w, self.h, self.title = width, height, title

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:  # noqa: N803
        return self.w, self.h

    def draw(self) -> None:
        c = self.canv
        left, bottom, top = 18.0, 14.0, 12.0
        w, h = self.w - left - 4, self.h - bottom - top
        most = max(self.counts, default=0) or 1
        c.setFont("Helvetica-Bold", 7.5)
        c.drawString(0, self.h - 8, self.title)
        bar = w / max(len(self.counts), 1)
        c.setFillColor(_BLUE)
        for k, n in enumerate(self.counts):
            c.rect(left + k * bar + 0.5, bottom, bar - 1, h * n / most, stroke=0, fill=1)
        c.setStrokeColor(colors.black)
        c.setLineWidth(0.5)
        c.line(left, bottom, left + w, bottom)
        c.line(left, bottom, left, bottom + h)
        c.setFillColor(colors.black)
        c.setFont("Helvetica", 6.5)
        c.drawRightString(left - 2, bottom + h - 3, str(most))
        c.drawRightString(left - 2, bottom - 2, "0")
        if len(self.edges) > 1:
            for k in (0, len(self.edges) // 2, len(self.edges) - 1):
                c.drawCentredString(left + w * k / (len(self.edges) - 1), bottom - 8,
                                    f"{self.edges[k]:.2f}")  # fmt: skip


#: The predicted error's colours from good to bad: at none, the target and twice the
#: target.
_RAMP: Final = ((0.0, (26, 152, 80)), (1.0, (254, 224, 139)), (2.0, (215, 48, 39)))


def _ramp(ratio: np.ndarray) -> np.ndarray:
    """RGB of error / target ratios along :data:`_RAMP`."""
    at = [r for r, _ in _RAMP]
    return np.stack([np.interp(ratio, at, [c[k] for _, c in _RAMP]) for k in range(3)],
                    axis=-1).astype(np.uint8)  # fmt: skip


class _Legend(Flowable):
    """The predicted error's colour bar, in metres, and the no-estimate swatch."""

    def __init__(self, target_m: float, width: float) -> None:
        super().__init__()
        self.target, self.w = target_m, width

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:  # noqa: N803
        return self.w, 30

    def draw(self) -> None:
        c = self.canv
        bar = self.w * 0.6
        lo, hi = _RAMP[0][0], _RAMP[-1][0]
        steps = 60
        rgb = _ramp(lo + (hi - lo) * np.arange(steps) / (steps - 1))
        for k in range(steps):
            c.setFillColorRGB(*(float(v) / 255 for v in rgb[k]))
            c.rect(k * bar / steps, 10, bar / steps + 0.3, 8, stroke=0, fill=1)
        c.setFillColor(colors.black)
        c.setStrokeColor(colors.black)
        c.setLineWidth(0.5)
        c.setFont("Helvetica", 6.5)
        for ratio in (0.0, 0.5, 1.0, 1.5, 2.0):
            x = bar * (ratio - lo) / (hi - lo)
            c.line(x, 8, x, 10)
            c.drawCentredString(x, 1, f"{ratio * self.target:.3g} m")
        c.setFillColor(colors.HexColor("#e6e6e6"))
        c.rect(bar + 8, 10, 8, 8, stroke=1, fill=1)
        c.setFillColor(colors.black)
        c.drawString(bar + 19, 11.5, "no estimate")
        c.setFont("Helvetica-Bold", 7)
        c.drawString(0, 22, "Predicted error (yellow: the target)")


# ----------------------------------------------------------------------------- inputs


@dataclass(frozen=True, slots=True)
class Inputs:
    """What the pictures are drawn from, as paths on this machine."""

    image: Path  # the image as delivered (or the AOI clip it was cut to)
    supplier_rpc: Path | None  # the supplier's RPC when the mission gave it apart
    corrected_rpc: Path | None  # the exported .RPB; None for D and F
    after_image: Path | None  # the image the corrected RPC is for (the clip for an AOI)
    ortho: Path | None
    dem: tuple[Path, ...]
    geoid: Path | None
    #: Where the corrected image's pixel (0, 0) is in the image (row, column): an AOI
    #: clip's corner.
    offset: tuple[int, int] = (0, 0)


def inputs(qa: dict[str, Any], resolve: Callable[[str], Path], supplier_rpc: str | None) -> Inputs:
    """The files of a QA JSON's run, ``resolve`` turning a stored path into this machine's."""
    job = qa.get("job") or {}
    out = (qa.get("rpc_out") or {}).get("rpb") or {}
    clip = (qa.get("rpc_out") or {}).get("clip") or {}
    crop = clip.get("crop") or {}
    image = resolve(job["image"])
    after = (resolve(clip["path"]) if clip.get("path") else image) if "path" in out else None
    return Inputs(
        image=image,
        supplier_rpc=None if supplier_rpc is None else resolve(supplier_rpc),
        corrected_rpc=resolve(out["path"]) if "path" in out else None,
        after_image=after,
        ortho=resolve(job["ortho"]) if job.get("ortho") else None,
        dem=tuple(resolve(d) for d in job.get("dem") or []),
        geoid=resolve(job["geoid"]) if job.get("geoid") else None,
        offset=(int(crop.get("row0", 0)), int(crop.get("col0", 0))),
    )


#: How far the correction moved the image: at the centre (metres, then east and north
#: metres) and the most at a corner, metres.
Moved = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class _Shift:
    """Where the corrected RPC puts the image against the supplier's: ground metres east
    and north, at the scene's mean height."""

    supplier: RpcModel
    corrected: RpcModel
    offset: tuple[int, int]
    size: tuple[int, int]  # the corrected image's rows and columns

    @classmethod
    def of(cls, f: Inputs) -> _Shift | None:
        if f.corrected_rpc is None or f.after_image is None:
            return None
        with open_image(f.after_image) as src:
            size = (src.height, src.width)
        return cls(review.drawn(f.image, f.supplier_rpc, f.dem, f.geoid).model,
                   review.drawn(f.after_image, f.corrected_rpc, f.dem, f.geoid).model,
                   f.offset, size)  # fmt: skip

    def at_pixels(self, line: np.ndarray, samp: np.ndarray) -> tuple[np.ndarray, ...]:
        """At the corrected image's pixels: lon, lat (by the supplier's RPC), and the move
        east and north, metres; NaN where either RPC does not reach the ground."""
        h = np.full(np.shape(line), self.corrected.height_off)
        a = self.supplier.image_to_ground(line + self.offset[0], samp + self.offset[1], h)
        b = self.corrected.image_to_ground(line, samp, h)
        east = (b.lon - a.lon) * M_PER_DEG * np.cos(np.radians(a.lat))
        north = (b.lat - a.lat) * M_PER_DEG
        return a.lon, a.lat, east, north

    def at(self, lon: float, lat: float) -> tuple[float, float]:
        """The move east and north, metres, at a place on the ground (NaN off the image)."""
        line, samp = self.supplier.ground_to_image(lon, lat, self.corrected.height_off)
        _, _, e, n = self.at_pixels(np.atleast_1d(line - self.offset[0]),
                                    np.atleast_1d(samp - self.offset[1]))  # fmt: skip
        return float(e[0]), float(n[0])

    def field(self, n: int = FIELD_N) -> tuple[np.ndarray, ...]:
        """:meth:`at_pixels` on an ``n`` by ``n`` grid of cell centres over the image."""
        rows = (np.arange(n) + 0.5) * self.size[0] / n
        cols = (np.arange(n) + 0.5) * self.size[1] / n
        line, samp = np.meshgrid(rows, cols, indexing="ij")
        return self.at_pixels(line.ravel(), samp.ravel())

    def moved(self) -> Moved | None:
        """The move at the image's centre and the most at a corner; None if one of them
        does not reach the ground."""
        r, c = self.size[0] - 1.0, self.size[1] - 1.0
        _, _, e, n = self.at_pixels(np.array([r / 2, 0, 0, r, r]), np.array([c / 2, 0, c, 0, c]))
        m = np.hypot(e, n)
        if not np.isfinite(m).all():
            return None
        return float(m[0]), float(e[0]), float(n[0]), float(m[1:].max())


def _moved(s: Moved) -> str:
    centre, east, north, corner = s
    ew = f"{abs(east):.2f} m {'east' if east >= 0 else 'west'}"
    ns = f"{abs(north):.2f} m {'north' if north >= 0 else 'south'}"
    return (f"moves the image {centre:.2f} m at its centre ({ew}, {ns}) and up to "
            f"{corner:.2f} m at a corner")  # fmt: skip


def _footprint(f: Inputs) -> Ring:
    """The image's outline at its mean height, lon/lat, corner to corner."""
    with open_image(f.image) as src:
        size = (src.height, src.width)
    drawn = review.drawn(f.image, f.supplier_rpc, f.dem, f.geoid)
    lon, lat = corners_to_ground(drawn.model, size, [drawn.model.height_off], edges=True)
    # top-left, top-right, bottom-left, bottom-right, centre: round the corners in order
    return [(float(lon[i]), float(lat[i])) for i in (0, 1, 3, 2)]


def _box(ring: Ring, margin: float) -> Box:
    lons, lats = [p[0] for p in ring], [p[1] for p in ring]
    w, s, e, n = min(lons), min(lats), max(lons), max(lats)
    pad = margin * max(e - w, n - s)
    return w - pad, s - pad, e + pad, n + pad


def _around(lon: float, lat: float, side_m: float) -> Box:
    """The lon/lat box ``side_m`` on a side centred on a place."""
    dlat = side_m / 2 / M_PER_DEG
    dlon = dlat / math.cos(math.radians(lat))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def _width_m(box: Box) -> float:
    mid = math.radians((box[1] + box[3]) / 2)
    return max((box[2] - box[0]) * M_PER_DEG * math.cos(mid), (box[3] - box[1]) * M_PER_DEG)


def _blocks(qa: dict[str, Any], *, kept: bool = False) -> list[dict[str, Any]]:
    """The QA's measured check blocks (only those the check kept, with ``kept``)."""
    return [b for b in qa.get("check_blocks") or []
            if isinstance(b, dict) and not (kept and b.get("rejected"))]  # fmt: skip


def _inside(ring: Ring, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """True for the places inside ``ring`` (crossing number)."""
    out = np.zeros(np.shape(lon), bool)
    for (x0, y0), (x1, y1) in zip(ring, [*ring[1:], ring[0]], strict=True):
        cross = (y0 > lat) != (y1 > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = x0 + (lat - y0) * (x1 - x0) / (y1 - y0)
        out ^= cross & (lon < at)
    return out


def _spots(qa: dict[str, Any], within: Box, side_m: float, n: int,
           footprint: Ring) -> list[tuple[float, float]]:  # fmt: skip
    """``n`` places for close-ups, spread out: among the kept check points (else the kept
    tie points) whose close-up lies in ``within`` and in the image's ``footprint``, the one
    nearest the middle, then each time the one farthest from those chosen, while the
    close-ups overlap little."""
    mid = ((within[0] + within[2]) / 2, (within[1] + within[3]) / 2)
    half = _around(*mid, side_m)
    dlon, dlat = (half[2] - half[0]) / 2, (half[3] - half[1]) / 2
    inner = (within[0] + dlon, within[1] + dlat, within[2] - dlon, within[3] - dlat)
    if inner[0] > inner[2] or inner[1] > inner[3]:  # the area is smaller than a close-up
        return []
    found = [(b["lon"], b["lat"]) for b in _blocks(qa, kept=True)]
    found = found or [(t[0], t[1]) for t in qa.get("tie_sample") or [] if t[3]]
    pts = np.array([p for p in found
                    if inner[0] <= p[0] <= inner[2] and inner[1] <= p[1] <= inner[3]]
                   ).reshape(-1, 2)  # fmt: skip
    if len(pts):  # each close-up's corners on the image
        ok = np.ones(len(pts), bool)
        for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            ok &= _inside(footprint, pts[:, 0] + sx * dlon, pts[:, 1] + sy * dlat)
        pts = pts[ok]
    if not len(pts):
        return [mid]
    x, y = _east_north(mid[0], mid[1], pts[:, 0], pts[:, 1])
    chosen = [int(np.argmin(np.hypot(x, y)))]
    # how far each is from the nearest chosen, the larger of east and north: over three
    # quarters of a close-up's side, two close-ups share at most a quarter of each
    near = np.maximum(abs(x - x[chosen[0]]), abs(y - y[chosen[0]]))
    while len(chosen) < n and near.max() > 0.75 * side_m:
        k = int(np.argmax(near))
        chosen.append(k)
        near = np.minimum(near, np.maximum(abs(x - x[k]), abs(y - y[k])))
    return [(float(pts[k, 0]), float(pts[k, 1])) for k in chosen]


def _predicted(v: _View, faded: np.ndarray, qa: dict[str, Any],
               inside: np.ndarray) -> np.ndarray | None:  # fmt: skip
    """The predicted error over the view (``faded``, its picture as :func:`_faded` makes
    it) (Lior, 13 Dec): at each place the error of the
    kept check points weighted by inverse distance squared, never below the image's CE90;
    light grey farther than :data:`NO_ESTIMATE` spacings from all; None with no check
    points or no target."""
    blocks = _blocks(qa, kept=True)
    target = qa.get("target_ce90_m")
    if not blocks or not isinstance(target, (int, float)) or target <= 0:
        return None
    floor = float(qa.get("ce90_m") or 0.0)
    blon = np.array([b["lon"] for b in blocks])
    blat = np.array([b["lat"] for b in blocks])
    mag = np.hypot([b["east_m"] for b in blocks], [b["north_m"] for b in blocks])
    lon0, lat0 = float(blon.mean()), float(blat.mean())
    bx, by = _east_north(lon0, lat0, blon, blat)
    # the median distance to the nearest other check point (points at one place count
    # once); a view's quarter with one
    d = np.hypot(bx[:, None] - bx[None, :], by[:, None] - by[None, :])
    d[d < 1.0] = np.inf
    nearest_other = d.min(axis=1)
    nearest_other = nearest_other[np.isfinite(nearest_other)]
    spacing = (float(np.median(nearest_other)) if nearest_other.size
               else v.width * v.ground_px() / 4)  # fmt: skip
    step = 4
    cols = np.arange(0, v.width, step) + step / 2
    rows = np.arange(0, v.height, step) + step / 2
    lon, lat = v.lonlat(cols[None, :], rows[:, None])
    gx, gy = np.broadcast_arrays(*_east_north(lon0, lat0, lon, lat))
    wsum = np.zeros(gx.shape)
    wmag = np.zeros(gx.shape)
    nearest = np.full(gx.shape, np.inf)
    for k in range(len(blocks)):
        d = np.hypot(gx - bx[k], gy - by[k])
        nearest = np.minimum(nearest, d)
        w = 1.0 / np.maximum(d, 1.0) ** 2
        wsum += w
        wmag += w * mag[k]
    est = np.maximum(wmag / wsum, floor)

    def up(a: np.ndarray) -> np.ndarray:  # the coarse grid to the view's pixels
        return np.repeat(np.repeat(a, step, 0), step, 1)[: v.height, : v.width]

    colour = up(_ramp(est / target))
    known = up(nearest <= NO_ESTIMATE * spacing)
    out = faded.copy()
    show = inside & known
    out[show] = (0.65 * colour[show] + 0.35 * out[show]).astype(np.uint8)
    out[inside & ~known] = 230
    return out


def _mask(v: _View, ring: Ring) -> np.ndarray:
    """True inside ``ring`` in the view's pixels."""
    img = PilImage.new("1", (v.width, v.height), 0)
    ImageDraw.Draw(img).polygon(v.ring(ring), fill=1)
    return np.asarray(img, bool)


def _arrow_scale(lengths: np.ndarray, picture_m: float,
                 share: float = 0.12) -> tuple[float, float]:  # fmt: skip
    """How many times longer than life to draw arrows of ``lengths`` metres so the longest
    is about ``share`` of a picture ``picture_m`` across (never shorter than life), and the
    key's length, metres: both round numbers."""
    top = float(lengths.max(initial=0.0))
    if not top > 0:
        return 1.0, 1.0
    return max(1.0, _nice(share * picture_m / top)), _nice(top)


# ------------------------------------------------------------------------------ text

_STYLES = getSampleStyleSheet()
_BODY = ParagraphStyle("body", parent=_STYLES["BodyText"], fontSize=8.5, leading=11)
_BADGE = ParagraphStyle("badge", parent=_BODY, fontSize=22, leading=26,
                        textColor=colors.white, alignment=1)  # fmt: skip
_SMALL = ParagraphStyle("small", parent=_BODY, fontSize=7.5, leading=9.5)
_NOTE = ParagraphStyle("note", parent=_SMALL, textColor=colors.HexColor("#444444"))
_FIGURE = ParagraphStyle("figure", parent=_BODY, fontSize=15, leading=18)
_H1 = ParagraphStyle("h1", parent=_STYLES["Heading1"], fontSize=16, spaceAfter=4)
_H2 = ParagraphStyle("h2", parent=_STYLES["Heading2"], fontSize=11.5, spaceBefore=8,
                     spaceAfter=4)  # fmt: skip
_GRADE = {"A": colors.HexColor("#1a7f37"), "B": colors.HexColor("#1a7f37"),
          "C": colors.HexColor("#b35900"), "D": colors.HexColor("#b42318"),
          "F": colors.HexColor("#b42318")}  # fmt: skip
_ORANGE: Final = colors.HexColor("#ff5a00")
_BLUE: Final = colors.HexColor("#0066ff")
_GREEN: Final = colors.HexColor("#0b8a3e")
_RED: Final = colors.HexColor("#d0021b")
#: The supplier's error in a close-up: apart from the grey picture.
_YELLOW: Final = colors.HexColor("#f5c400")
_RULE: Final = colors.HexColor("#dddddd")
_GREY: Final = colors.HexColor("#666666")


def _esc(v: object) -> str:
    return str(v).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _num(v: object, unit: str = "", digits: int = 2) -> str:
    if v is None:
        return NONE
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{digits}f}{unit}"
    return f"{v}{unit}"


def _plural(n: object, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _table(
    rows: Sequence[tuple[str, object]], widths: tuple[float, float] = (45 * mm, 125 * mm)
) -> Table:
    # A Paragraph takes a newline for a space: a value's lines break with <br/>.
    t = Table([[Paragraph(_esc(k), _SMALL), Paragraph(_esc(v).replace("\n", "<br/>"), _SMALL)]
               for k, v in rows],
              colWidths=widths, hAlign="LEFT")  # fmt: skip
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#555555")),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.25, _RULE),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))  # fmt: skip
    return t


def _grid(header: Sequence[str], rows: Sequence[Sequence[object]]) -> Table:
    data = [[Paragraph(f"<b>{_esc(h)}</b>", _SMALL) for h in header]]
    data += [[Paragraph(_esc(c), _SMALL) for c in r] for r in rows]
    t = Table(data, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.25, _RULE),
                           ("TOPPADDING", (0, 0), (-1, -1), 1),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))  # fmt: skip
    return t


def _row(
    cells: Sequence[Flowable | list[Flowable]], widths: Sequence[float] | None = None
) -> Table:
    """Flowables side by side."""
    t = Table([list(cells)], colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))  # fmt: skip
    return t


def _tiles(items: Sequence[tuple[str, str, str]]) -> Table:
    """Key figures: each a label, a large value and a line under it."""
    cells = [[Paragraph(f"<font color='#555555'>{_esc(label)}</font>", _SMALL),
              Paragraph(f"<b>{_esc(value)}</b>", _FIGURE), Paragraph(_esc(under), _NOTE)]
             for label, value, under in items]  # fmt: skip
    t = Table([cells], colWidths=[170 * mm / len(items)] * len(items), hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.5, _RULE),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, _RULE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f8fa")),
            ]
        )
    )
    return t


def _check_rows(name: str, c: dict[str, Any] | None) -> list[tuple[str, object]]:
    if not c:
        return [(name, "not run")]
    if not c.get("possible"):
        return [(name, f"{c.get('family')}: not possible ({c.get('usable_blocks')} usable blocks)")]
    return [(name, f"{c.get('family')}: CE90 {_num(c.get('ce90_m'), ' m')}, RMSE "
                   f"{_num(c.get('rmse_m'), ' m')}, {c.get('check_blocks')} of "
                   f"{c.get('measured_blocks')} measured blocks kept, "
                   f"{c.get('rejected_blocks')} rejected")]  # fmt: skip


# ---------------------------------------------------------------------------- report

#: The files a run writes, by their key in ``rpc_out``, as the report names them.
_WRITTEN: Final = (("rpb", "RPC (RPB)"), ("native", "RPC (the supplier's format)"),
                   ("image", "image with its RPC"), ("clip", "the AOI's clip"))  # fmt: skip


def _licence(tag: dict[str, Any] | None) -> str:
    """An image's licence tag in a line: recorded and shown, never enforced (FR-SRC-004)."""
    tag = tag or {}
    parts = [f"{label} {tag[k]}" for k, label in (("provider", "provider"),
             ("licence", "licence"), ("order_id", "order")) if tag.get(k)]  # fmt: skip
    return ", ".join(parts) or "not recorded"


def _summary(qa: dict[str, Any], unit: str, grade: str, moved: Moved | None) -> list[Flowable]:
    """The title, the grade and what it means, the key figures, the image and the job."""
    job = qa.get("job") or {}
    checked = "verified independently" if qa.get("verified") else "not verified independently"
    said = (
        f"<b>{_esc(qa.get('action') or '')}</b><br/>CE90 {_num(qa.get('ce90_m'), ' m')} "
        f"against a target of {_num(qa.get('target_ce90_m'), ' m')}; {checked}"
        + ("; needs review" if qa.get("review") else "")
    )
    head = Table([[Paragraph(f"<b>{_esc(grade)}</b>", _BADGE),
                   Paragraph(said, _BODY)]],
                 colWidths=(16 * mm, 154 * mm), hAlign="LEFT")  # fmt: skip
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), _GRADE.get(grade, colors.grey)),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                              ("ALIGN", (0, 0), (0, 0), "CENTER")]))  # fmt: skip
    story: list[Flowable] = [Paragraph(f"Geo-registration report: {_esc(unit)}", _H1), head,
                             Spacer(1, 6)]  # fmt: skip
    ties = qa.get("tie_stats") or {}
    ver = qa.get("verifier") or {}
    story += [_tiles([
        ("CE90", _num(qa.get("ce90_m"), " m"), f"target {_num(qa.get('target_ce90_m'), ' m')}"),
        ("Correction", NONE if moved is None else f"{moved[0]:.2f} m",
         "no corrected RPC" if moved is None else f"at the centre; up to {moved[3]:.2f} m at a "
                                                  "corner"),
        ("Tie points kept", _num(ties.get("kept", qa.get("tie_points"))),
         f"of {ties['count']} fitted; {_num(qa.get('held_out'))} more held out"
         if "count" in ties else ""),
        ("Check points kept", _num(ver.get("check_blocks")),
         f"{ver.get('rejected_blocks', 0)} rejected" if ver else "not checked"),
    ]), Spacer(1, 4)]  # fmt: skip
    if qa.get("reasons"):
        story.append(Paragraph("Reasons: " + _esc("; ".join(qa["reasons"])), _BODY))
    if grade in {"D", "F"}:
        story.append(Paragraph("<b>Not registered:</b> no refined RPC was exported "
                               "(FR-OUT-010).", _BODY))  # fmt: skip
    sensor = qa.get("sensor") or {}
    angles = (f"{_num(sensor.get('off_nadir_deg'), '°', 1)}, "
              f"{_num(sensor.get('sun_elevation_deg'), '°', 1)}")  # fmt: skip
    story += [Paragraph("Image", _H2), _table([
        ("Image", job.get("image", unit)),
        ("Satellite", sensor.get("satellite") or NONE),
        ("Acquired", sensor.get("acquired") or NONE),
        ("Off-nadir, sun elevation", angles),
        ("Ground sample distance", _num(qa.get("gsd_m") or sensor.get("gsd_m"), " m")),
        ("Bands", ", ".join(map(str, sensor.get("bands") or [])) or NONE),
        ("Licence", _licence(job.get("licence"))),
    ])]  # fmt: skip
    out = qa.get("rpc_out") or {}
    written: dict[str, str] = {}  # path: kind, each file once
    for k, kind in _WRITTEN:
        if isinstance(p := out.get(k), dict) and "path" in p:
            written.setdefault(p["path"], kind)
    if isinstance(o := qa.get("ortho_out"), dict) and "path" in o:
        written.setdefault(o["path"], "orthoimage")
    story += [Paragraph("Job and provenance", _H2), _table([
        ("Job", job.get("job_id", NONE)),
        ("Submitted by", job.get("owner", NONE)),
        ("Area", job.get("area") or "the whole image"),
        ("Orthophoto", job.get("ortho") or "none (image to image)"),
        ("Heights", ", ".join(job.get("dem") or []) or NONE),
        ("Geoid", job.get("geoid") or NONE),
        ("Engine", job.get("engine", NONE)),
        ("Exported", job.get("exported_at", NONE)),
        ("Files written", "\n".join(f"{kind}: {p}" for p, kind in written.items()) or "none"),
    ])]  # fmt: skip
    return story


Tile = Callable[[int, int, int], bytes | None]


def _memo(tile: Tile) -> Tile:
    """``tile`` drawn once per tile: neighbouring close-ups share tiles."""
    return functools.cache(tile)


@dataclass(slots=True)
class _Place:
    """A close-up: its view, the orthophoto and the image before and after there, and the
    offsets measured in the pictures (before, then after if there is one)."""

    v: _View
    ortho: np.ndarray
    before: np.ndarray
    after: np.ndarray | None = None
    offsets: tuple[tuple[float, float] | None, ...] = ()

    def measure(self, after: Tile | None,
                search: float) -> tuple[tuple[float, float] | None, ...]:  # fmt: skip
        """The offsets, measured once: before, and after through ``after``'s tiles."""
        gp = self.v.ground_px()
        if not self.offsets:
            self.offsets = (_offset(self.before, self.ortho, gp, search),)
        if after is not None and self.after is None:
            self.after = self.v.draw(after)
            self.offsets = (self.offsets[0], _offset(self.after, self.ortho, gp, search))
        return self.offsets


@dataclass(slots=True)
class _Scene:
    """What the pictures share, each made once: the run, its footprint, the whole image's
    view and its drawing (the orthophoto, else the image), the close-ups' places and the
    tiles drawn."""

    qa: dict[str, Any]
    f: Inputs
    area: Sequence[Ring]
    shift: _Shift | None
    footprint: Ring = ()
    whole: Box = (0.0, 0.0, 0.0, 0.0)
    shown: Box = (0.0, 0.0, 0.0, 0.0)  # the close-ups': the AOI's, else the whole
    side: float = 0.0  # a close-up's, metres
    square: float = 0.0  # a close-up's checkerboard squares, metres
    search: float = _SEARCH_M  # how far a close-up's offset is looked for, metres
    #: Whether the close-ups passed the checks for detail and agreement (else the best
    #: of those that did not).
    screened: bool = True
    spots: list[tuple[float, float]] = field(default_factory=list)
    #: Each close-up's drawings and measured offsets, by its place.
    drawn: dict[tuple[float, float], _Place] = field(default_factory=dict)
    v: _View | None = None
    base: np.ndarray | None = None
    faded: np.ndarray | None = None
    ortho_tile: Tile = field(init=False)
    before: Tile = field(init=False)
    after: Tile | None = field(init=False)

    def __post_init__(self) -> None:
        f = self.f
        ortho = f.ortho
        self.ortho_tile = _memo(lambda z, x, y: None if ortho is None
                                else review.geo_tile(ortho, z, x, y))  # fmt: skip
        self.before = self._tiles(f.image, f.supplier_rpc)
        self.after = (None if f.corrected_rpc is None or f.after_image is None
                      else self._tiles(f.after_image, f.corrected_rpc))  # fmt: skip

    def _tiles(self, image: Path, rpc: Path | None) -> Tile:
        dem, geoid, whole = list(self.f.dem), self.f.geoid, self.f.image
        return _memo(lambda z, x, y: review.image_tile(image, z, x, y, rpc=rpc, dem=dem,
                                                       geoid=geoid, whole=whole))  # fmt: skip

    def view(self) -> tuple[_View, np.ndarray, np.ndarray]:
        """The whole image's view, its drawing and that drawing faded; the first call
        also finds the footprint, the areas shown and the close-ups' places."""
        if self.v is None or self.base is None or self.faded is None:
            self.footprint = _footprint(self.f)
            self.whole = _box(self.footprint, 0.05)
            area = [p for ring in self.area for p in ring]
            self.shown = _box(area, AOI_MARGIN) if area else self.whole
            gsd = self.qa.get("gsd_m")
            side = max(CLOSE_M, CLOSE_PX * gsd if isinstance(gsd, (int, float)) else 0.0)
            mid = ((self.shown[0] + self.shown[2]) / 2, (self.shown[1] + self.shown[3]) / 2)
            error = math.hypot(*self.shift.at(*mid)) if self.shift is not None else math.nan
            error = error if math.isfinite(error) else 0.0
            self.search = max(_SEARCH_M, 1.5 * error)
            self.square = 5.0 * math.ceil(max(CLOSE_SQUARE_M,
                                              CLOSE_SQUARE_ERRORS * error) / 5)  # fmt: skip
            # at least CLOSE_M and CLOSE_ACROSS squares, at most a third of the area shown,
            # in whole tens
            side = min(max(side, CLOSE_ACROSS * self.square), _width_m(self.shown) / 3)
            self.side = max(10.0, 10.0 * round(side / 10))
            if self.f.ortho is not None:  # close-ups need an orthophoto to set against
                self.spots = self._detailed(_spots(self.qa, self.shown, self.side,
                                                   3 * CLOSE_UPS, self.footprint))  # fmt: skip
            self.v = _View.around(self.whole)
            self.base = self.v.draw(self.ortho_tile if self.f.ortho is not None
                                    else self.before)  # fmt: skip
            self.faded = _faded(self.base)
        return self.v, self.base, self.faded

    def _detailed(self, spots: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Of ``spots``, the CLOSE_UPS with the most long straight edges (roads, roofs,
        field edges: their steps at the square borders show) among those with enough
        edges in the orthophoto and the image and where the two correlate (a field, water
        or changed ground shows nothing), in their order; the one with the most edges if
        none qualifies."""
        best, most = spots[:1], -1.0
        good: list[tuple[float, tuple[float, float]]] = []
        for spot in spots:
            v = _View.around(_around(*spot, self.side))
            p = self.drawn[spot] = _Place(v, v.draw(self.ortho_tile), v.draw(self.before))
            edges = _edges(p.ortho)
            share = min(_edge_share(edges, p.ortho), _edge_share(_edges(p.before), p.before))
            if share >= MIN_EDGES and self._agrees(spot, p):
                good.append((_lines_m(edges, v.ground_px()), spot))
            elif share > most:
                best, most = [spot], share
        top = {spot for _, spot in sorted(good, reverse=True)[:CLOSE_UPS]}
        self.screened = bool(good)
        chosen = [spot for _, spot in good if spot in top] or best
        self.drawn = {spot: self.drawn[spot] for spot in chosen}  # the rest is not shown
        for p in self.drawn.values():
            p.measure(self.after, self.search)
        return chosen

    def _agrees(self, spot: tuple[float, float], p: _Place) -> bool:
        """Whether the offsets measured at ``spot`` are real: found, before near the
        supplier's error there and after near the nearest check point's error."""
        p.measure(None, self.search)
        move = self.shift.at(*spot) if self.shift is not None else (math.nan, math.nan)
        off = p.offsets[0]
        if off is None or (all(map(math.isfinite, move)) and math.dist(off, (-move[0], -move[1]))
                           > max(_AGREE_M, math.hypot(*move) / 2)):  # fmt: skip
            return False
        if self.after is None:
            return True
        after = p.measure(self.after, self.search)[1]
        b = self.check_near(spot)
        return after is not None and (
            b is None or math.dist(after, (b["east_m"], b["north_m"])) <= _AGREE_M
        )

    def check_near(self, spot: tuple[float, float]) -> dict[str, Any] | None:
        """The kept check point nearest ``spot`` within its close-up, if any."""
        blocks = _blocks(self.qa, kept=True)
        if not blocks:
            return None
        x, y = _east_north(*spot, [b["lon"] for b in blocks], [b["lat"] for b in blocks])
        near = int(np.argmin(np.hypot(x, y)))
        return blocks[near] if math.hypot(x[near], y[near]) <= self.side / 2 else None

    def marks(self, v: _View, **more: Any) -> _Marks:
        """Marks with the image's outline and the AOI, a scale bar and a north arrow."""
        rings = [(v.ring(self.footprint), _ORANGE)] + [(v.ring(r), _BLUE) for r in self.area]
        return _Marks(rings=rings, ground_px=v.ground_px(), **more)


def _overview(s: _Scene) -> list[Flowable]:
    """The footprint and AOI map with the close-ups marked (their checkerboards,
    FR-CHK-002/003, follow: a whole-image board is too small to show a shift, Lior,
    13 Dec)."""
    v, base, _ = s.view()
    f = s.f
    marks = s.marks(v)
    for k, (lon, lat) in enumerate(s.spots, 1):
        w, so, e, n = _around(lon, lat, s.side)
        marks.boxes.append((*v.pixel(w, n), *v.pixel(e, so), str(k)))
    caption = "The image's outline (orange)" + (", the AOI (blue)" if s.area else "")
    caption += ", the close-ups (numbered)" if marks.boxes else ""
    caption += " over the orthophoto" if f.ortho is not None else ""
    story: list[Flowable] = [
        Paragraph("Footprint" + (" and area of interest" if s.area else ""), _H2),
        _Picture(_over(base, base), 165 * mm, marks, caption, max_h=200 * mm),
    ]
    return story


_COMPASS: Final = ("north", "north-east", "east", "south-east", "south", "south-west", "west",
                   "north-west")  # fmt: skip


def _towards(east: float, north: float) -> str:
    """The compass direction of a move east and north."""
    bearing = math.degrees(math.atan2(east, north)) % 360
    return f"{_COMPASS[round(bearing / 45) % 8]} (bearing {bearing:.0f}°)"


def _close_ups(s: _Scene) -> list[Flowable]:
    """A few places at the image's own resolution, before and after, as checkerboards
    against the orthophoto with squares small enough that a shift breaks roads and edges
    at their borders (Lior, 13 Dec)."""
    s.view()
    spots, side_m = s.spots, s.side
    if not spots:
        return []
    story: list[Flowable] = [
        Paragraph(f"Close-ups: checkerboard against the orthophoto ({s.square:g} m squares)",
                  _H2),
        Paragraph(f"{_plural(len(spots), 'place')} {_distance(side_m)} across at the image's "
                  "own resolution, numbered as on the footprint map: the image through the "
                  "supplier's RPC (before) and the corrected RPC (after) in alternating "
                  "squares with the orthophoto. An offset shows as roads and edges that break "
                  "at the square borders; after the correction they run straight on. "
                  + ("Only places with detail in both, where the offset measured in the "
                     "pictures agrees with the run, are shown; " if s.screened else
                     "No place had enough detail in both, or an offset measured in the "
                     "pictures that agrees with the run, so this is the most detailed and "
                     "may show little; ")
                  + "the image is softened to the "
                  "orthophoto's sharpness and the orthophoto takes the image's tones, so that "
                  "only an offset shows at the borders. The yellow arrow "
                  "is the supplier's error there, which way and how far it put the image; "
                  "the green one is the error left at the nearest check point. Each is "
                  "drawn longer than life, by one factor for the page, in the keys."
                  + ("" if s.after is not None else " No corrected RPC was exported for this "
                     "grade, so there is no after picture."), _BODY),
    ]  # fmt: skip
    moves = [s.shift.at(*spot) if s.shift is not None else (math.nan, math.nan)
             for spot in spots]  # fmt: skip
    checks = [s.check_near(spot) for spot in spots]
    # one exaggeration for each kind of arrow on the page, so close-ups compare
    errors = [math.hypot(*m) for m in moves if all(map(math.isfinite, m))]
    lefts = [math.hypot(b["east_m"], b["north_m"]) for b in checks if b is not None]
    # one softening for the page: the orthophoto's sharpness is its resolution's, the same
    # everywhere, though one place's ground may read sharper or softer
    soft = float(np.median([_soft_as(p.before, p.ortho) for p in s.drawn.values()]))
    for k, ((lon, lat), move, b) in enumerate(zip(spots, moves, checks, strict=True), 1):
        p = s.drawn[lon, lat]
        v = p.v
        board = v.checker(s.square, lat)
        measured = [f"{when} {math.hypot(*off):.1f} m {_towards(*off)}" if off is not None
                    else f"{when} not measurable"
                    for when, off in zip(("before", "after"), p.offsets, strict=False)]  # fmt: skip
        # the image as soft as the orthophoto and in its tones: only an offset shows
        drawn = _blurred(p.before, soft)
        later = None if p.after is None else _blurred(p.after, soft)
        ortho = _matched(p.ortho, drawn)
        gp = v.ground_px()
        notes = [f"{abs(lat):.5f}°{'N' if lat >= 0 else 'S'} "
                 f"{abs(lon):.5f}°{'E' if lon >= 0 else 'W'}"]  # fmt: skip
        before, after = _Marks(ground_px=gp), _Marks(ground_px=gp)
        if all(map(math.isfinite, move)):
            size = math.hypot(*move)
            notes.append(f"the supplier's RPC put the image {size:.2f} m off here; the "
                         f"correction moved it {_towards(*move)}")  # fmt: skip
            # the error is the opposite of the correction: drawn where the image sits
            # against the orthophoto, longer than life so it reads
            _arrows(v, np.array([[lon, lat]]), -np.array([move]), _YELLOW, before,
                    share=0.15, name="supplier's error ", longest=max(errors))  # fmt: skip
        if b is not None:
            notes.append(f"the check point here is off by "
                         f"{math.hypot(b['east_m'], b['north_m']):.2f} m after the "
                         "correction")  # fmt: skip
            _arrows(v, np.array([[b["lon"], b["lat"]]]),
                    np.array([[b["east_m"], b["north_m"]]]), _GREEN, after,
                    share=0.15, name="error left ", longest=max(lefts))  # fmt: skip
        notes.append("offset measured in the pictures: " + ", ".join(measured))
        pictures = [_Picture(_bordered(_over(drawn, ortho, board), board), 84 * mm, before,
                             f"{k} · Before: the supplier's RPC")]  # fmt: skip
        if later is not None:
            pictures.append(_Picture(_bordered(_over(later, ortho, board), board), 84 * mm, after,
                                     f"{k} · After: the corrected RPC"))  # fmt: skip
        story.append(KeepTogether([
            Paragraph(f"<b>{k}</b> · " + _esc("; ".join(notes)), _SMALL), Spacer(1, 2),
            _row(pictures), Spacer(1, 8),
        ]))  # fmt: skip
    return story


def _arrows(v: _View, at: np.ndarray, move: np.ndarray, colour: Colour, marks: _Marks, *,
            share: float = 0.12, name: str = "",
            longest: float | None = None) -> None:  # fmt: skip
    """Arrows of ``move`` (rows of east and north, metres) at ``at`` (rows of lon and lat),
    longer than life by a round factor, and their key (``name``d), onto ``marks``; none for
    none. The longest (or an arrow ``longest`` metres, to share a factor with other
    pictures) is about ``share`` of the picture."""
    if not len(move):
        return
    gp = v.ground_px()
    lengths = np.hypot(move[:, 0], move[:, 1]) if longest is None else np.array([longest])
    times, key = _arrow_scale(lengths, v.width * gp, share)
    marks.key = (
        key * times / gp,
        f"{name}{_distance(key)} (drawn \N{MULTIPLICATION SIGN}{times:g})",
        colour,
    )
    for (x, y), (e, n) in zip(at, move, strict=True):
        px, py = v.pixel(float(x), float(y))
        marks.arrows.append((px, py, e * times / gp, -n * times / gp, colour))


def _errors(s: _Scene) -> list[Flowable]:
    """The correction and the error left at each check point as arrows, and the predicted
    error over the image."""
    v, _, faded = s.view()
    pictures: list[Flowable] = []
    if s.shift is not None:
        lon, lat, east, north = s.shift.field()
        ok = np.isfinite(east) & np.isfinite(north)
        marks = s.marks(v)
        _arrows(v, np.c_[lon[ok], lat[ok]], np.c_[east[ok], north[ok]], _ORANGE, marks)
        pictures.append(_Picture(faded, 84 * mm, marks, "The correction"))
    if blocks := _blocks(s.qa):
        kept = _blocks(s.qa, kept=True)
        marks = s.marks(v, crosses=[(*v.pixel(b["lon"], b["lat"]), _RED)
                                    for b in blocks if b.get("rejected")])  # fmt: skip
        _arrows(v, np.array([(b["lon"], b["lat"]) for b in kept]).reshape(-1, 2),
                np.array([(b["east_m"], b["north_m"]) for b in kept]).reshape(-1, 2),
                _GREEN, marks)  # fmt: skip
        pictures.append(_Picture(faded, 84 * mm, marks, "The error left at the check points"))
    if not pictures:
        return []
    story: list[Flowable] = [KeepTogether([
        Paragraph("The correction and the error left", _H2),
        Paragraph("Left: where the corrected RPC moves the image against the supplier's, at "
                  "the scene's mean height. Right: where the orthophoto puts each independent "
                  "check point against the corrected image (red crosses: rejected as "
                  "outlying). The arrows are drawn longer than life, as the key in each "
                  "picture's corner shows.", _BODY),
        Spacer(1, 3), _row(pictures),
    ])]  # fmt: skip
    predicted = _predicted(v, faded, s.qa, _mask(v, s.footprint))
    if predicted is not None:
        story.append(KeepTogether([
            Paragraph("Predicted error", _H2),
            Paragraph("Each place gets the error measured at its nearest check points, "
                      "weighted by distance and never below the image's CE90 "
                      f"({_num(s.qa.get('ce90_m'), ' m')}); farther than "
                      f"{NO_ESTIMATE:g} check-point spacings from all of them there is no "
                      "estimate.", _BODY),
            Spacer(1, 3),
            _Picture(predicted, 130 * mm, s.marks(v), max_h=100 * mm),
            Spacer(1, 3), _Legend(float(s.qa["target_ce90_m"]), 130 * mm),
        ]))  # fmt: skip
    return story


def _cells(grid: list[list[int]]) -> Table:
    """The kept tie points per cell of the image, shaded by count (pink: none)."""
    most = max((max(r) for r in grid), default=0) or 1
    t = Table([[str(n) for n in r] for r in grid], colWidths=[11 * mm] * len(grid[0]),
              rowHeights=[8 * mm] * len(grid), hAlign="LEFT")  # fmt: skip
    style: list[Any] = [("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.white),
                        ("FONTSIZE", (0, 0), (-1, -1), 7.5)]  # fmt: skip
    for r, line in enumerate(grid):
        for c, n in enumerate(line):
            a = 0.12 + 0.88 * n / most
            fill = colors.Color(1 - a, 1 - 0.6 * a, 1) if n else colors.HexColor("#f3d6d6")
            style.append(("BACKGROUND", (c, r), (c, r), fill))
            if n and a > 0.6:
                style.append(("TEXTCOLOR", (c, r), (c, r), colors.white))
    t.setStyle(TableStyle(style))
    return t


def _ties(s: _Scene) -> list[Flowable]:
    """The tie points: numbers, spread, residuals and where they are."""
    t = s.qa.get("tie_stats")
    if not isinstance(t, dict) or not t.get("count"):
        return []
    count = int(t["count"])
    held = int(s.qa.get("held_out") or 0)
    kept = int(t.get("kept", count))
    gsd = s.qa.get("gsd_m")
    rows: list[tuple[str, object]] = [
        ("Found", f"{count + held}: {count} fitted, {held} held out to check the fit"
                  if held else f"{count}"),
        ("Kept by the fit", f"{kept} of the {count} fitted ({100 * kept / count:.0f}%); "
                            f"{count - kept} given no weight as outlying"),
    ]  # fmt: skip
    if "cells" in t:
        rows += [("Spread", f"in {t['cells']} of the image's {t['cells_total']} cells (a 4 by "
                            "4 grid)"),
                 ("Outline", f"their convex hull covers {100 * t['hull_ratio']:.0f}% of the "
                             "image")]  # fmt: skip
    res = t.get("residual_m") or {}
    names = (("mean", "Mean residual"), ("median", "Median residual"), ("rmse", "RMSE"),
             ("p90", "90th percentile"), ("max", "Largest"))  # fmt: skip
    for key, name in names:
        if key in res:
            px = f" ({res[key] / gsd:.2f} px)" if isinstance(gsd, (int, float)) and gsd else ""
            rows.append((name, f"{res[key]:.3f} m{px}"))
    story: list[Flowable] = [Paragraph("Tie points", _H2),
                             Paragraph("The matches between the image and the orthophoto that "
                                       "the correction was fitted to, and their residuals "
                                       "after the fit.", _BODY),
                             Spacer(1, 3), _table(rows)]  # fmt: skip
    side: list[Flowable | list[Flowable]] = []
    if isinstance(grid := t.get("grid"), list) and grid and grid[0]:
        side.append([Paragraph("<b>Kept tie points per cell</b> (the image's first lines at "
                               "the top; pink: none)", _SMALL),
                     Spacer(1, 2), _cells(grid)])  # fmt: skip
    if isinstance(h := res.get("histogram"), dict) and h.get("counts"):
        bars: list[Flowable] = [_Bars(h["counts"], h["edges_m"], 85 * mm, 42 * mm,
                                      "Residuals of the kept tie points, metres")]  # fmt: skip
        if isinstance(top := res.get("max"), (int, float)) and top > h["edges_m"][-1]:
            bars.append(Paragraph(f"The last bar also holds the few beyond "
                                  f"{h['edges_m'][-1]:.2f} m, up to the largest, {top:.2f} m.",
                                  _NOTE))  # fmt: skip
        side.append(bars)
    if side:
        story += [Spacer(1, 8), _row(side, [80 * mm, 90 * mm][: len(side)])]
    if sample := s.qa.get("tie_sample") or []:
        v, _, faded = s.view()
        marks = s.marks(v)
        for lon, lat, _, ok in sample:
            x, y = v.pixel(lon, lat)
            (marks.dots if ok else marks.crosses).append((x, y, _BLUE if ok else _RED))
        shown = "all" if len(sample) >= count else f"{len(sample)} of the {count}"
        story.append(KeepTogether([
            Paragraph("Where they are", _H2),
            _Picture(faded, 130 * mm, marks,
                     f"Tie points ({shown}): kept (blue), given no weight (red)",
                     max_h=105 * mm),
        ]))  # fmt: skip
    return story


def _quality(qa: dict[str, Any], grade: str, moved: Moved | None) -> list[Flowable]:
    """The QA details and the operator's GCPs."""
    bias = qa.get("bias") or {}
    aoi = qa.get("aoi") or {}
    correction = "a shift only" if bias.get("shift_only") else "an affine correction"
    if moved is not None:
        correction += f"; it {_moved(moved)}"
    rows: list[tuple[str, object]] = [
        ("Grade", f"{grade}: {qa.get('action') or ''}"),
        ("CE90", f"{_num(qa.get('ce90_m'), ' m')} (target {_num(qa.get('target_ce90_m'), ' m')})"),
        *_check_rows("Independent check", qa.get("verifier")),
        ("Tie points", f"{qa.get('tie_points', NONE)} fitted, {qa.get('held_out', NONE)} held out"),
        ("Correction", correction if bias else "none"),
        ("Route and matcher", f"{qa.get('route', NONE)}, {qa.get('matcher', NONE)}"),
        ("Terrain error", _num(qa.get("terrain_error_m"), " m")),
        ("Height model LE90", _num(qa.get("dem_le90_m"), " m")),
    ]  # fmt: skip
    if aoi:
        rows.append(("AOI scope", aoi.get("scope", NONE)))
        rows += _check_rows("Check inside the AOI", aoi.get("inside"))
        rows += _check_rows("Check outside the AOI", aoi.get("outside"))
    if isinstance(adj := qa.get("adjustment"), dict) and adj.get("mode") != "image":
        rows.append(("Adjustment", f"{adj.get('mode')} over {_plural(adj.get('images'), 'image')}"
                                   f", {adj.get('tie_points')} tie points"))  # fmt: skip
    if qa.get("warnings"):
        rows.append(("Warnings", "\n".join(qa["warnings"])))
    story: list[Flowable] = [Paragraph("Quality", _H2), _table(rows)]
    g = qa.get("gcps")
    if isinstance(g, dict) and g.get("points"):
        story.append(Paragraph("Ground control points", _H2))
        story.append(Paragraph(f"{g.get('control')} control, {g.get('check')} check, "
                               f"{g.get('off')} switched off; check CE90 "
                               f"{_num(g.get('check_ce90_m'), ' m')}, {g.get('outliers')} "
                               "flagged as outlying.", _BODY))  # fmt: skip
        story.append(_grid(("Point", "Use", "Source", "Line residual", "Sample residual",
                            "Outlying"),
                           [(p.get("id"), p.get("use"), p.get("source_name") or p.get("source"),
                             _num((p.get("residual_m") or {}).get("line"), " m"),
                             _num((p.get("residual_m") or {}).get("sample"), " m"),
                             "yes" if p.get("outlier") else "")
                            for p in g["points"]]))  # fmt: skip
    return story


def _audit_and_log(qa: dict[str, Any], events: Sequence[str], made: str) -> list[Flowable]:
    audit = qa.get("audit") or {}
    story: list[Flowable] = [Paragraph("Audit", _H2), _table([
        ("Audit log head", audit.get("head") or "not kept for this run"),
        ("Verifier", (qa.get("verifier") or {}).get("family", NONE)),
    ]), Paragraph("Processing log", _H2)]  # fmt: skip
    if len(events) > LOG_LINES:
        story.append(Paragraph(f"The last {LOG_LINES} of {len(events)} entries.", _SMALL))
    story += [Paragraph(_esc(line), _SMALL) for line in list(events)[-LOG_LINES:]]
    # the report is made before the job ends: say where its log stops
    story.append(Paragraph(f"<i>this report written, {made}</i>", _SMALL))
    return story


def _drawn(what: str, make: Callable[[], list[Flowable]]) -> list[Flowable]:
    """``make()``'s pages, or a note on why they cannot be drawn."""
    try:
        return make()
    except ValueError as exc:  # an RPC that does not project, an orthophoto with no CRS
        return [Paragraph(f"The {what} cannot be drawn: {_esc(exc)}", _BODY)]
    except OSError:  # its message names this machine's folders
        return [Paragraph(f"The {what} cannot be drawn: a file cannot be read.", _BODY)]


def build(qa: dict[str, Any], f: Inputs, *, unit: str | None = None, area: Sequence[Ring] = (),
          events: Sequence[str] = ()) -> bytes:  # fmt: skip
    """The PDF of one image's run: ``qa`` its QA JSON, ``f`` its files, ``unit`` its queue
    entry (``<image>`` or ``<image>@<area>``), ``area`` the AOI's outer rings (lon/lat) for
    an AOI job, ``events`` the job's processing log."""
    unit = unit or str(qa.get("image") or f.image.stem)
    job = qa.get("job") or {}
    grade = str(qa.get("grade") or "?")
    try:
        shift = _Shift.of(f)
        moved = None if shift is None else shift.moved()
    except (ValueError, OSError):  # the pictures say why
        shift, moved = None, None
    s = _Scene(qa, f, area, shift)
    story = _summary(qa, unit, grade, moved)
    for what, make in (("pictures", _overview), ("close-ups", _close_ups),
                       ("error pictures", _errors), ("tie-point pages", _ties)):  # fmt: skip
        if part := _drawn(what, functools.partial(make, s)):
            story += [PageBreak(), *part]
    made = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    story += [PageBreak(), *_quality(qa, grade, moved), *_audit_and_log(qa, events, made)]

    marking = str(job.get("marking") or "")

    def marked(canvas: Canvas) -> None:
        """The deployment's classification, centred at the top and bottom of the page
        (restricted mode, NFR-SEC-005)."""
        if not marking:
            return
        canvas.saveState()
        canvas.setFont("Helvetica-Bold", 9)
        canvas.setFillColor(colors.black)
        canvas.drawCentredString(A4[0] / 2, A4[1] - 6 * mm, marking)
        canvas.drawCentredString(A4[0] / 2, 4 * mm, marking)
        canvas.restoreState()

    def footer(canvas: Canvas, doc: BaseDocTemplate) -> None:
        marked(canvas)
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(_GREY)
        canvas.drawString(20 * mm, 10 * mm, f"{unit} · grade {grade} · made {made}")
        canvas.drawRightString(190 * mm, 10 * mm, f"page {doc.page}")
        canvas.restoreState()

    def header(canvas: Canvas, doc: BaseDocTemplate) -> None:
        footer(canvas, doc)
        canvas.saveState()
        canvas.setFillColor(_GRADE.get(grade, colors.grey))
        canvas.rect(20 * mm, A4[1] - 11 * mm, 3 * mm, 3 * mm, stroke=0, fill=1)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(_GREY)
        canvas.drawString(24.5 * mm, A4[1] - 10.6 * mm, f"Geo-registration report: {unit}")
        canvas.setStrokeColor(_RULE)
        canvas.line(20 * mm, A4[1] - 12.5 * mm, 190 * mm, A4[1] - 12.5 * mm)
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                      topMargin=16 * mm, bottomMargin=16 * mm, title=f"{unit} report",
                      author=str(job.get("owner", "")), subject="Geo-registration report",
                      creator=str(job.get("engine", "georeg")),
                      keywords=[f"georeg-log:{len(events)}"]
                      ).build(story, onFirstPage=footer, onLaterPages=header)  # fmt: skip
    return buf.getvalue()


#: How the PDF's keywords carry the number of log entries it was made with.
_LOGGED: Final = re.compile(rb"/Keywords \(georeg-log:(\d+)\)")


def logged(report: bytes) -> int | None:
    """How many entries of its job's log a report holds; None for one that does not say."""
    found = _LOGGED.search(report)
    return None if found is None else int(found[1])


def report_path(qa_path: Path) -> Path:
    """Where the report of the QA JSON ``qa_path`` goes: ``<image>_report.pdf`` beside it."""
    return qa_path.with_name(qa_path.name.removesuffix("_qa.json") + "_report.pdf")


def write_report(qa_path: Path, resolve: Callable[[str], Path], *,
                 supplier_rpc: str | None = None, area: dict[str, Any] | None = None,
                 events: Sequence[str] = ()) -> Path:  # fmt: skip
    """Write the report of the run whose QA JSON is ``qa_path`` beside it, and return its
    path. ``resolve`` turns a stored path into this machine's; ``supplier_rpc`` is the
    supplier's RPC sidecar (stored) when the mission gave one apart; ``area`` the AOI's
    GeoJSON geometry for an AOI job."""
    qa = review.load_qa(qa_path)
    unit = qa_path.name.removesuffix("_qa.json")
    pdf = build(qa, inputs(qa, resolve, supplier_rpc), unit=unit, area=area_rings(area),
                events=events)  # fmt: skip
    path = report_path(qa_path)
    atomic_write(path, lambda p: p.write_bytes(pdf))
    return path


__all__ = ["Inputs", "area_rings", "build", "inputs", "logged", "outer_rings", "report_path",
           "write_report"]  # fmt: skip
