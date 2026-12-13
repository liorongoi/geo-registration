"""The per-image PDF report (SRS FR-OUT-007, FR-CHK-002, FR-CHK-003, FR-CHK-005).

One PDF per finished image, ``<image>_report.pdf`` beside its QA JSON, made from what the
run wrote: the QA JSON, the image as delivered, the corrected ``.RPB`` and the orthophoto.
It holds the image's metadata and the job's provenance, the grade and its reasons, a map
of the image's footprint and AOI, the checkerboard of the image against the orthophoto
before (the supplier's RPC) and after (the corrected one), the QA and audit details, and a
summary of the processing log.

The pictures are drawn with the review's own tiles (:mod:`georeg.coordinator.review`), so
the report shows what the review screen shows. The checkerboard's squares fit the area
shown: about eight across, rounded to the viewer's sizes (Lior, 13 Dec). For an AOI the
pictures cover the AOI and a margin of a fifth of its size on each side.
"""

from __future__ import annotations

import io
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from PIL import Image as PilImage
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

from georeg.coordinator import review
from georeg.geometry.height import M_PER_DEG
from georeg.geometry.rpc import corners_to_ground
from georeg.parsers.rpc import open_image
from georeg.qa.report import atomic_write

#: The checkerboard's square sides on the ground, metres: the viewer's (FR-CHK-004).
SQUARES: Final = (10, 25, 50, 100, 250)
#: Squares across the area shown, about.
ACROSS: Final = 8
#: The widest a picture is drawn, pixels.
PICTURE_PX: Final = 768
#: The margin around an AOI, as a part of its larger side.
AOI_MARGIN: Final = 0.2
#: The processing log's last entries the report lists.
LOG_LINES: Final = 40
_MAX_ZOOM: Final = 20
#: The highest a picture is drawn on the page, points (an A4 frame is about 750).
PICTURE_MAX_H: Final = 150 * mm
#: What a missing value shows as.
NONE: Final = "\N{EN DASH}"
_HALF: Final = 20037508.342789244

Ring = Sequence[tuple[float, float]]  # lon, lat


def outer_rings(geometry: dict[str, Any]) -> list[Ring]:
    """The outer rings of a GeoJSON Polygon or MultiPolygon, lon/lat."""
    polygons = geometry["coordinates"]
    if geometry.get("type") == "Polygon":
        polygons = [polygons]
    return [[(float(x), float(y)) for x, y, *_ in poly[0]] for poly in polygons if poly]


def square_for(width_m: float) -> int:
    """The square side, metres, that puts about :data:`ACROSS` squares across ``width_m``."""
    want = width_m / ACROSS
    return min(SQUARES, key=lambda s: abs(math.log(s / want)) if want > 0 else s)


def _merc(lon: float, lat: float) -> tuple[float, float]:
    x = math.radians(lon) * 6378137.0
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * 6378137.0
    return x, y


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
    def around(cls, box: tuple[float, float, float, float]) -> _View:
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


class _Picture(Flowable):
    """A picture with outlines drawn over it (rings in its pixels), ``width`` wide at most
    and :data:`PICTURE_MAX_H` high at most: a tall footprint fits the page."""

    def __init__(self, rgb: np.ndarray, width: float,
                 rings: Sequence[tuple[Ring, colors.Color]] = (),
                 caption: str = "") -> None:  # fmt: skip
        super().__init__()
        buf = io.BytesIO()
        PilImage.fromarray(rgb).save(buf, format="PNG", compress_level=1)
        self.image = ImageReader(buf)
        self.scale = min(width / rgb.shape[1], PICTURE_MAX_H / rgb.shape[0])
        self.w = rgb.shape[1] * self.scale
        self.h = rgb.shape[0] * self.scale
        self.rings = rings
        self.caption = caption

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:  # noqa: N803
        return self.w, self.h + (12 if self.caption else 0)

    def draw(self) -> None:
        c = self.canv
        top = 12 if self.caption else 0
        c.drawImage(self.image, 0, 0, self.w, self.h)
        c.setStrokeColor(colors.black)
        c.rect(0, 0, self.w, self.h, stroke=1, fill=0)
        for ring, colour in self.rings:
            if len(ring) < 2:
                continue
            c.setStrokeColor(colour)
            c.setLineWidth(1.5)
            path = c.beginPath()
            for k, (x, y) in enumerate(ring):
                px, py = x * self.scale, self.h - y * self.scale
                path.lineTo(px, py) if k else path.moveTo(px, py)
            path.close()
            c.drawPath(path, stroke=1, fill=0)
        if self.caption:
            c.setFont("Helvetica-Bold", 8)
            c.setFillColor(colors.black)
            c.drawString(0, self.h + top - 9, self.caption)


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


def inputs(qa: dict[str, Any], resolve: Callable[[str], Path], supplier_rpc: str | None) -> Inputs:
    """The files of a QA JSON's run, ``resolve`` turning a stored path into this machine's."""
    job = qa.get("job") or {}
    out = (qa.get("rpc_out") or {}).get("rpb") or {}
    clip = ((qa.get("rpc_out") or {}).get("clip") or {}).get("path")
    image = resolve(job["image"])
    return Inputs(
        image=image,
        supplier_rpc=None if supplier_rpc is None else resolve(supplier_rpc),
        corrected_rpc=resolve(out["path"]) if "path" in out else None,
        after_image=(resolve(clip) if clip else image) if "path" in out else None,
        ortho=resolve(job["ortho"]) if job.get("ortho") else None,
        dem=tuple(resolve(d) for d in job.get("dem") or []),
        geoid=resolve(job["geoid"]) if job.get("geoid") else None,
    )


def _footprint(f: Inputs) -> Ring:
    """The image's outline at its mean height, lon/lat, corner to corner."""
    with open_image(f.image) as src:
        size = (src.height, src.width)
    drawn = review.drawn(f.image, f.supplier_rpc, f.dem, f.geoid)
    lon, lat = corners_to_ground(drawn.model, size, [drawn.model.height_off], edges=True)
    # top-left, top-right, bottom-left, bottom-right, centre: round the corners in order
    return [(float(lon[i]), float(lat[i])) for i in (0, 1, 3, 2)]


def _box(ring: Ring, margin: float) -> tuple[float, float, float, float]:
    lons, lats = [p[0] for p in ring], [p[1] for p in ring]
    w, s, e, n = min(lons), min(lats), max(lons), max(lats)
    pad = margin * max(e - w, n - s)
    return w - pad, s - pad, e + pad, n + pad


def _width_m(box: tuple[float, float, float, float]) -> float:
    mid = math.radians((box[1] + box[3]) / 2)
    return max((box[2] - box[0]) * M_PER_DEG * math.cos(mid), (box[3] - box[1]) * M_PER_DEG)


# ------------------------------------------------------------------------------ text

_STYLES = getSampleStyleSheet()
_BODY = ParagraphStyle("body", parent=_STYLES["BodyText"], fontSize=8.5, leading=11)
_BADGE = ParagraphStyle("badge", parent=_BODY, fontSize=22, leading=26,
                        textColor=colors.white, alignment=1)  # fmt: skip
_SMALL = ParagraphStyle("small", parent=_BODY, fontSize=7.5, leading=9.5)
_H1 = ParagraphStyle("h1", parent=_STYLES["Heading1"], fontSize=16, spaceAfter=4)
_H2 = ParagraphStyle("h2", parent=_STYLES["Heading2"], fontSize=11.5, spaceBefore=8,
                     spaceAfter=4)  # fmt: skip
_GRADE = {"A": colors.HexColor("#1a7f37"), "B": colors.HexColor("#1a7f37"),
          "C": colors.HexColor("#b35900"), "D": colors.HexColor("#b42318"),
          "F": colors.HexColor("#b42318")}  # fmt: skip
_ORANGE: Final = colors.HexColor("#ff5a00")
_BLUE: Final = colors.HexColor("#0066ff")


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


def _table(
    rows: Sequence[tuple[str, object]], widths: tuple[float, float] = (45 * mm, 125 * mm)
) -> Table:
    # A Paragraph takes a newline for a space: a value's lines break with <br/>.
    t = Table([[Paragraph(_esc(k), _SMALL), Paragraph(_esc(v).replace("\n", "<br/>"), _SMALL)]
               for k, v in rows],
              colWidths=widths, hAlign="LEFT")  # fmt: skip
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#555555")),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#dddddd")),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))  # fmt: skip
    return t


def _grid(header: Sequence[str], rows: Sequence[Sequence[object]]) -> Table:
    data = [[Paragraph(f"<b>{_esc(h)}</b>", _SMALL) for h in header]]
    data += [[Paragraph(_esc(c), _SMALL) for c in r] for r in rows]
    t = Table(data, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#dddddd")),
                           ("TOPPADDING", (0, 0), (-1, -1), 1),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))  # fmt: skip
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


def _summary(qa: dict[str, Any], unit: str, grade: str) -> list[Flowable]:
    """The title, the grade and what it means, the image and the job."""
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
                             Spacer(1, 4)]  # fmt: skip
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
    ])]  # fmt: skip
    out = qa.get("rpc_out") or {}
    written = [p["path"] for k in ("rpb", "native", "image", "clip")
               if isinstance(p := out.get(k), dict) and "path" in p]  # fmt: skip
    if isinstance(o := qa.get("ortho_out"), dict) and "path" in o:
        written.append(o["path"])
    story += [Paragraph("Job and provenance", _H2), _table([
        ("Job", job.get("job_id", NONE)),
        ("Submitted by", job.get("owner", NONE)),
        ("Area", job.get("area") or "the whole image"),
        ("Orthophoto", job.get("ortho") or "none (image to image)"),
        ("Heights", ", ".join(job.get("dem") or []) or NONE),
        ("Geoid", job.get("geoid") or NONE),
        ("Engine", job.get("engine", NONE)),
        ("Exported", job.get("exported_at", NONE)),
        ("Files written", "\n".join(written) or "none"),
    ])]  # fmt: skip
    return story


def _pictures(f: Inputs, area: Sequence[Ring]) -> list[Flowable]:
    """The footprint and AOI map, and the checkerboard before and after (FR-CHK-002/003)."""
    footprint = _footprint(f)
    whole = _box(footprint, 0.05)
    shown = _box([p for ring in area for p in ring], AOI_MARGIN) if area else whole
    side = square_for(_width_m(shown))
    dem = list(f.dem)

    def ortho_tile(z: int, x: int, y: int) -> bytes | None:
        return None if f.ortho is None else review.geo_tile(f.ortho, z, x, y)

    def image_tile(image: Path, rpc: Path | None) -> Callable[[int, int, int], bytes | None]:
        return lambda z, x, y: review.image_tile(image, z, x, y, rpc=rpc, dem=dem,
                                                 geoid=f.geoid, whole=f.image)  # fmt: skip

    before = image_tile(f.image, f.supplier_rpc)
    v = _View.around(whole)
    base = v.draw(ortho_tile if f.ortho is not None else before)
    rings: list[tuple[Ring, colors.Color]] = [([v.pixel(*p) for p in footprint], _ORANGE)]
    caption = "The image's outline (orange)"
    if area:
        rings += [([v.pixel(*p) for p in ring], _BLUE) for ring in area]
        caption += ", the AOI (blue)"
    if f.ortho is not None:
        caption += " over the orthophoto"
    story: list[Flowable] = [
        Paragraph("Footprint" + (" and area of interest" if area else ""), _H2),
        _Picture(_over(base, base), 120 * mm, rings, caption),
    ]
    if f.ortho is None:
        return story
    if shown != whole:  # an AOI: its own, closer view
        v = _View.around(shown)
        base = v.draw(ortho_tile)
    ortho = base  # the whole image: the footprint's orthophoto, drawn once
    board = v.checker(side, (shown[1] + shown[3]) / 2)
    halves: list[Flowable] = [_Picture(_over(v.draw(before), ortho, board), 82 * mm,
                                       caption="Before: the supplier's RPC")]  # fmt: skip
    if f.corrected_rpc is not None and f.after_image is not None:
        after = image_tile(f.after_image, f.corrected_rpc)
        halves.append(_Picture(_over(v.draw(after), ortho, board), 82 * mm,
                               caption="After: the corrected RPC"))  # fmt: skip
    grid = Table([halves], hAlign="LEFT")
    grid.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("VALIGN", (0, 0), (-1, -1), "TOP")]))  # fmt: skip
    story += [
        Paragraph(f"Checkerboard against the orthophoto ({side} m squares)", _H2),
        Paragraph("The image and the orthophoto in alternating squares: an offset shows as "
                  "breaks in roads and edges at the square borders.", _BODY),
        KeepTogether(grid),
    ]  # fmt: skip
    if f.corrected_rpc is None:
        story.append(Paragraph("No corrected RPC was exported for this grade, so there is no "
                               "after picture.", _BODY))  # fmt: skip
    return story


def _quality(qa: dict[str, Any], grade: str) -> list[Flowable]:
    """The QA details and the operator's GCPs."""
    bias = qa.get("bias") or {}
    aoi = qa.get("aoi") or {}
    correction = "a shift only" if bias.get("shift_only") else "an affine correction"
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
        rows.append(("Adjustment", f"{adj.get('mode')} over {adj.get('images')} images, "
                                   f"{adj.get('tie_points')} tie points"))  # fmt: skip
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


def _audit_and_log(qa: dict[str, Any], events: Sequence[str]) -> list[Flowable]:
    audit = qa.get("audit") or {}
    story: list[Flowable] = [Paragraph("Audit", _H2), _table([
        ("Audit log head", audit.get("head") or "not kept for this run"),
        ("Verifier", (qa.get("verifier") or {}).get("family", NONE)),
    ]), Paragraph("Processing log", _H2)]  # fmt: skip
    if len(events) > LOG_LINES:
        story.append(Paragraph(f"The last {LOG_LINES} of {len(events)} entries.", _SMALL))
    story += [Paragraph(_esc(line), _SMALL) for line in list(events)[-LOG_LINES:] or ["none"]]
    return story


def build(qa: dict[str, Any], f: Inputs, *, unit: str | None = None, area: Sequence[Ring] = (),
          events: Sequence[str] = ()) -> bytes:  # fmt: skip
    """The PDF of one image's run: ``qa`` its QA JSON, ``f`` its files, ``unit`` its queue
    entry (``<image>`` or ``<image>@<area>``), ``area`` the AOI's outer rings (lon/lat) for
    an AOI job, ``events`` the job's processing log."""
    unit = unit or str(qa.get("image") or f.image.stem)
    job = qa.get("job") or {}
    grade = str(qa.get("grade") or "?")
    try:
        pictures = _pictures(f, area)
    except ValueError as exc:  # an RPC that does not project, an orthophoto with no CRS
        pictures = [Paragraph(f"The pictures cannot be drawn: {_esc(exc)}", _BODY)]
    except OSError:  # its message names this machine's folders
        pictures = [Paragraph("The pictures cannot be drawn: a file cannot be read.", _BODY)]
    story = [*_summary(qa, unit, grade), PageBreak(), *pictures, PageBreak(),
             *_quality(qa, grade), *_audit_and_log(qa, events)]  # fmt: skip
    made = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    def footer(canvas: Canvas, doc: BaseDocTemplate) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(20 * mm, 10 * mm, f"{unit} · grade {grade} · made {made}")
        canvas.drawRightString(190 * mm, 10 * mm, f"page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                      topMargin=16 * mm, bottomMargin=16 * mm, title=f"{unit} report",
                      author=str(job.get("owner", "")), subject="Geo-registration report",
                      creator=str(job.get("engine", "georeg"))
                      ).build(story, onFirstPage=footer, onLaterPages=footer)  # fmt: skip
    return buf.getvalue()


def report_path(qa_path: Path) -> Path:
    """Where the report of the QA JSON ``qa_path`` goes: ``<image>_report.pdf`` beside it."""
    return qa_path.with_name(qa_path.name.removesuffix("_qa.json") + "_report.pdf")


def write_report(qa_path: Path, resolve: Callable[[str], Path], *,
                 supplier_rpc: str | None = None, area: Sequence[Ring] = (),
                 events: Sequence[str] = ()) -> Path:  # fmt: skip
    """Write the report of the run whose QA JSON is ``qa_path`` beside it, and return its
    path. ``resolve`` turns a stored path into this machine's; ``supplier_rpc`` is the
    supplier's RPC sidecar (stored) when the mission gave one apart."""
    qa = review.load_qa(qa_path)
    unit = qa_path.name.removesuffix("_qa.json")
    pdf = build(qa, inputs(qa, resolve, supplier_rpc), unit=unit, area=area, events=events)
    path = report_path(qa_path)
    atomic_write(path, lambda p: p.write_bytes(pdf))
    return path


__all__ = ["SQUARES", "Inputs", "build", "inputs", "outer_rings", "report_path", "square_for",
           "write_report"]  # fmt: skip
