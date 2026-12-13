"""A mission's GCP file (:mod:`georeg.gcp`) as the point editor reads and saves it.

The editor saves the whole file at once, every row checked as a mission would read it
(:func:`georeg.gcp.parse_gcps`), so a file it writes is one the run accepts. It writes only
``.csv`` files, through a temporary file and a rename; a cell a spreadsheet would run as a
formula is written with a leading quote, as :mod:`georeg.gcp_proposals` does.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Annotated, Final

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from georeg.gcp import COLUMNS, ID_LENGTH, MAX_ROWS, Source, Use, _to_wgs84, parse_gcps
from georeg.gcp_proposals import _safe
from georeg.qa.report import atomic_write

#: The most rows the editor saves or reads at once: a mission's points, not a survey.
MAX_EDITOR_ROWS: Final = 5000
#: The largest GCP file the editor opens.
MAX_FILE_BYTES: Final = 2_000_000


class GcpRow(BaseModel):
    """One point in one image, as the editor holds it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Annotated[str, Field(min_length=1, max_length=ID_LENGTH)]
    image: Annotated[str, Field(min_length=1, max_length=255)]
    line: Annotated[float, Field(allow_inf_nan=False)]
    sample: Annotated[float, Field(allow_inf_nan=False)]
    lon: Annotated[float, Field(ge=-180, le=180, allow_inf_nan=False)]
    lat: Annotated[float, Field(ge=-90, le=90, allow_inf_nan=False)]
    height: Annotated[float | None, Field(allow_inf_nan=False)] = None
    source: Source = Source.ORTHOPHOTO
    accuracy_m: Annotated[float, Field(gt=0, le=1000)]
    use: Use = Use.CONTROL
    source_name: Annotated[str, Field(max_length=200)] = ""


def _cells(r: GcpRow) -> list[str]:
    return [_safe(r.id), _safe(r.image), repr(r.line), repr(r.sample), repr(r.lon),
            repr(r.lat), "" if r.height is None else repr(r.height), r.source.value,
            repr(r.accuracy_m), r.use.value, _safe(r.source_name)]  # fmt: skip


def gcp_csv(rows: list[GcpRow]) -> str:
    """``rows`` as a GCP file. ValueError, naming the row, if a run would refuse it."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(_cells(r) for r in rows)
    text = out.getvalue()
    parse_gcps(csv.DictReader(io.StringIO(text)), {_safe(r.image) for r in rows})
    return text


def save(path: Path, rows: list[GcpRow]) -> None:
    """Write ``rows`` to ``path``, a ``.csv`` file in an existing folder."""
    if path.suffix.lower() != ".csv":
        raise ValueError("a GCP file's name ends in .csv")
    if not path.parent.is_dir():
        raise ValueError("its folder does not exist")
    if path.exists() and not path.is_file():
        raise ValueError("that name is taken by a folder")
    if path.exists() and not _is_gcp_file(path):
        raise ValueError(f"{path.name} is not a GCP file: choose another name")
    text = gcp_csv(rows)
    atomic_write(path, lambda p: p.write_text(text, encoding="utf-8"))


def _is_gcp_file(path: Path) -> bool:
    """Whether ``path`` starts with a GCP file's header, so saving may replace it."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f), [])
    except (OSError, UnicodeDecodeError, csv.Error):
        return False
    return {"id", "image", "line", "sample"} <= {h.strip() for h in header}


def _as_lon_lat(rows: list[dict[str, str]]) -> None:
    """Rows with no lon or lat but an x, y and epsg get the lon and lat they make, one
    transform per CRS; a row whose x, y and epsg make no position is left for the operator."""
    by_crs: dict[int, list[tuple[dict[str, str], float, float]]] = {}
    for row in rows:
        if row["lon"].strip() or row["lat"].strip():
            continue
        try:
            x, y, epsg = (float(row.get(k) or "") for k in ("x", "y", "epsg"))
            by_crs.setdefault(int(epsg), []).append((row, x, y))
        except ValueError:
            continue
    for epsg, group in by_crs.items():
        try:
            lon, lat = _to_wgs84(np.array([g[1] for g in group]), np.array([g[2] for g in group]),
                                 epsg)  # fmt: skip
        except ValueError:  # an unknown CRS
            continue
        for (row, _, _), x, y in zip(group, lon.tolist(), lat.tolist(), strict=True):
            row["lon"], row["lat"] = repr(x), repr(y)


def load(path: Path) -> list[dict[str, str]]:
    """The rows of the GCP file ``path``, as text by column, unchecked: the editor shows a
    file the run would refuse, so the operator can mend it. A position given as x, y and
    epsg comes back as lon and lat, as the run reads it."""
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path.name} is over {MAX_FILE_BYTES // 1_000_000} MB")
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows: list[dict[str, str]] = []
        for row in csv.DictReader(f):
            if len(rows) >= min(MAX_EDITOR_ROWS, MAX_ROWS):
                raise ValueError(f"{path.name} holds over {MAX_EDITOR_ROWS} points")
            rows.append({k: (row.get(k) or "") for k in (*COLUMNS, "x", "y", "epsg")})
    _as_lon_lat(rows)
    return [{k: row[k] for k in COLUMNS} for row in rows]
