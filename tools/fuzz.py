"""Fuzz targets for every parser of untrusted input (plan, Phase 6; SECURITY.md).

Each target takes the raw bytes an outside party controls (a vendor file, a service's
answer, a worker's report) and runs them through the same code the app runs on them. A
target may raise only the errors its callers handle, which the app turns into a message
for the operator; anything else (an IndexError, a RecursionError, a hang, a native crash)
is a finding.

Run one target under Atheris (Linux x86-64; Atheris is in the ``fuzz`` group)::

    uv run --group fuzz python tools/fuzz.py rpc_text -- -max_total_time=600

Every argument after ``--`` goes to libFuzzer. The seed corpus (valid files written by the
app's own writers) is written to ``fuzz-corpus/<target>/`` on the first run, and inputs
that broke a target go to ``fuzz-crashes/<target>/``. Copy a fixed crash into
``tests/fuzz-regressions/<target>/`` so the unit tests replay it on every PR.

``uv run python tools/fuzz.py --list`` prints the targets.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import functools
import io
import json
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import numpy as np
import rasterio
import rasterio.shutil
from rasterio.errors import NotGeoreferencedWarning, RasterioError
from rasterio.io import MemoryFile

from georeg import untrusted_json
from georeg.aoi import Aoi
from georeg.connectors.http import Connection, ConnectorError, ServiceClient
from georeg.connectors.image_search import summary
from georeg.connectors.ogc import arcgis_info, exception_text, wms_capabilities, wmts_capabilities
from georeg.connectors.stac import StacError, StacItem, search_pages
from georeg.gcp import COLUMNS, gcps_from_csv
from georeg.geometry.synthetic import scene_model
from georeg.jobs.nodes import NodeReport
from georeg.parsers.metadata import nrsc_metadata, parse_licence_tag, read_metadata
from georeg.parsers.rpc import (
    RpcFormatError,
    open_image,
    parse_rpc_text,
    read_rpc,
    rpc_from_gdal_metadata,
    rpc_to_gdal_metadata,
    rpc_to_text,
)
from georeg.parsers.rpc_dimap import parse_dimap
from georeg.parsers.rpc_write import TRE_LENGTH, nitf_rpc_tres, parse_rpb, rpc00b, rpc_to_rpb
from georeg.workflow import CatalogueSearch, wanted

ROOT: Final = Path(__file__).resolve().parents[1]
#: Fixed crashes, replayed by tests/unit/test_fuzz.py on every PR.
REGRESSIONS: Final = ROOT / "tests" / "fuzz-regressions"
#: Inputs larger than this are cut: every parser caps its input well below it.
MAX_LEN: Final = 64 * 1024


@dataclass(frozen=True, slots=True)
class Target:
    """One parser: ``run(data)`` may raise only ``expected``."""

    run: Callable[[bytes], object]
    expected: tuple[type[BaseException], ...]
    seeds: Callable[[], list[bytes]]
    doc: str


def _text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _pairs(data: bytes, sep: str) -> dict[str, str]:
    """``KEY<sep>value`` lines as a dict (GDAL metadata domains, vendor key files)."""
    lines = (line.partition(sep) for line in _text(data).splitlines() if sep in line)
    return {k: v for k, _, v in lines}


# ------------------------------------------------------------------ RPC sidecars


def _model_seeds() -> list[bytes]:
    return [rpc_to_text(scene_model()).encode(), b"LINE_OFF: 1 pixels\n"]


def _gdal_md_seeds() -> list[bytes]:
    md = rpc_to_gdal_metadata(scene_model())
    return ["\n".join(f"{k}={v}" for k, v in md.items()).encode()]


def _nitf_seed() -> bytes:
    """A NITF 2.1 image with one RPC00B TRE, as GDAL writes it (from a GeoTIFF's RPC)."""
    model = scene_model()
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        tif = Path(tmp) / "seed.tif"
        tif.write_bytes(_geotiff_seed())
        rasterio.shutil.copy(tif, Path(tmp) / "seed.ntf", driver="NITF")
        data = bytearray((Path(tmp) / "seed.ntf").read_bytes())
    ((at, _),) = nitf_rpc_tres(io.BytesIO(bytes(data)))
    data[at : at + TRE_LENGTH] = rpc00b(model)[0]
    return bytes(data)


def _dimap_seed() -> bytes:
    """A Pléiades Neo ``RPC_*.XML`` with the ground-to-image model only."""
    md = rpc_to_gdal_metadata(scene_model())
    inverse = "".join(
        f"<{k}_{i}>{v}</{k}_{i}>"
        for k in ("SAMP_NUM_COEFF", "SAMP_DEN_COEFF", "LINE_NUM_COEFF", "LINE_DEN_COEFF")
        for i, v in enumerate(md[k].split(), start=1)
    )
    validity = "".join(
        f"<{k}>{md[k]}</{k}>"
        for k in ("LONG_SCALE", "LONG_OFF", "LAT_SCALE", "LAT_OFF", "HEIGHT_SCALE",
                  "HEIGHT_OFF", "SAMP_SCALE", "SAMP_OFF", "LINE_SCALE", "LINE_OFF")
    )  # fmt: skip
    return (
        '<?xml version="1.0"?>\n<Dimap_Document><Rational_Function_Model><Global_RFM>'
        f"<GroundtoImage_Values>{inverse}</GroundtoImage_Values>"
        f"<RFM_Validity>{validity}</RFM_Validity></Global_RFM></Rational_Function_Model>"
        "</Dimap_Document>\n"
    ).encode()


@functools.cache
def _scratch() -> Path:
    """This process's folder for the image file GDAL opens (removed at exit)."""
    folder = tempfile.mkdtemp(prefix="georeg-fuzz-")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return Path(folder)


def _gdal_open(data: bytes) -> None:
    """Open the bytes with GDAL as the app opens an image file (any driver), then read
    its RPC and sensor metadata. A native crash here is GDAL's: report it upstream and pin
    a fixed rasterio."""
    image = _scratch() / "image"
    image.write_bytes(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open_image(image) as src:
            with contextlib.suppress(RpcFormatError):
                read_rpc(image, src)
            read_metadata(src)


def _geotiff_seed() -> bytes:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with MemoryFile() as mem:
            with mem.open(driver="GTiff", width=8, height=8, count=1, dtype="uint8") as dst:
                dst.write(np.zeros((1, 8, 8), np.uint8))
                dst.update_tags(ns="RPC", **rpc_to_gdal_metadata(scene_model()))
            return bytes(mem.read())


# ------------------------------------------------------------------ operator files


def _aoi_seeds() -> list[bytes]:
    ring = [[30.0, 40.0], [30.1, 40.0], [30.1, 40.1], [30.0, 40.0]]
    poly = {"type": "Polygon", "coordinates": [ring]}
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": poly}]}
    return [json.dumps(poly).encode(), json.dumps(fc).encode()]


def _gcps(data: bytes) -> None:
    gcps_from_csv(io.StringIO(_text(data), newline=""), ["a.tif", "b.tif"])


def _gcp_seeds() -> list[bytes]:
    header = ",".join([*COLUMNS, "x", "y", "epsg"])
    return [
        f"{header}\r\np1,a.tif,10.5,20.25,30.05,40.05,120,gnss,0.5,check,survey,,,\r\n"
        "p2,b.tif,11,21,,,,orthophoto,2,,,500000,4400000,32636\r\n".encode()
    ]


# ------------------------------------------------------------------ services


def _service(read: Callable[[ServiceClient], object], url: str) -> Callable[[bytes], None]:
    """A target that has ``read`` ask the service at ``url``, which answers the input."""

    def run(body: bytes) -> None:
        def answer(_: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=body)

        connection = Connection.model_validate({"url": url})
        with ServiceClient(connection, transport=httpx.MockTransport(answer), retries=0) as c:
            read(c)

    return run


_WMS_SEED: Final = b"""<?xml version="1.0"?>
<WMS_Capabilities version="1.3.0" xmlns="http://www.opengis.net/wms"><Service><Name>WMS</Name>
</Service><Capability><Request><GetMap><Format>image/png</Format></GetMap></Request>
<Layer><Title>root</Title><CRS>EPSG:4326</CRS><Layer><Name>ortho</Name><Title>Ortho</Title>
<EX_GeographicBoundingBox><westBoundLongitude>30</westBoundLongitude>
<eastBoundLongitude>31</eastBoundLongitude><southBoundLatitude>40</southBoundLatitude>
<northBoundLatitude>41</northBoundLatitude></EX_GeographicBoundingBox>
<Style><Name>default</Name></Style></Layer></Layer></Capability></WMS_Capabilities>"""

_WMTS_SEED: Final = b"""<?xml version="1.0"?>
<Capabilities xmlns="http://www.opengis.net/wmts/1.0" xmlns:ows="http://www.opengis.net/ows/1.1"
 version="1.0.0"><Contents><Layer><ows:Identifier>ortho</ows:Identifier>
<Style isDefault="true"><ows:Identifier>default</ows:Identifier></Style>
<Format>image/png</Format><TileMatrixSetLink><TileMatrixSet>g</TileMatrixSet>
</TileMatrixSetLink><ResourceURL format="image/png" resourceType="tile"
 template="https://wmts.invalid/{TileMatrix}/{TileRow}/{TileCol}.png"/></Layer>
<TileMatrixSet><ows:Identifier>g</ows:Identifier>
<ows:SupportedCRS>urn:ogc:def:crs:EPSG::4326</ows:SupportedCRS><TileMatrix>
<ows:Identifier>0</ows:Identifier><ScaleDenominator>279541132.0143589</ScaleDenominator>
<TopLeftCorner>90 -180</TopLeftCorner><TileWidth>256</TileWidth><TileHeight>256</TileHeight>
<MatrixWidth>2</MatrixWidth><MatrixHeight>1</MatrixHeight></TileMatrix></TileMatrixSet>
</Contents></Capabilities>"""


def _stac(data: bytes) -> None:
    """The page in ``data``, then the same page again for any next link it gives (which
    the paging loop check then refuses)."""
    page = untrusted_json.loads(data)

    def send(_method: str, _url: str, _body: object) -> object:
        return page

    for _ in search_pages(send, "https://stac.invalid/", {}, max_items=100):
        pass


def _stac_seeds() -> list[bytes]:
    asset = {"href": "a.tif", "type": "image/tiff", "roles": ["data"]}
    item = {"type": "Feature", "id": "a", "bbox": [30, 40, 31, 41], "properties": {},
            "links": [{"rel": "self", "href": "items/a"}], "assets": {"image": asset}}  # fmt: skip
    page = {"features": [item], "links": [{"rel": "next", "href": "?page=2"}]}
    return [json.dumps(page).encode()]


_WORKFLOW_SEARCH = CatalogueSearch(
    connection="0" * 32, min_cover=50,
    area={"type": "Polygon", "coordinates": [[[34, 31], [35, 31], [35, 32], [34, 31]]]},
)  # fmt: skip


def _stac_item(data: bytes) -> None:
    item = StacItem.from_json(untrusted_json.loads(data), base_url="https://stac.invalid/")
    # what a workflow reads of it: any footprint or date is kept or left out, never raised
    wanted([item], _WORKFLOW_SEARCH, None)
    summary(item, held=True)


def _node_report(data: bytes) -> None:
    NodeReport.from_json(untrusted_json.loads(data))


def _node_seeds() -> list[bytes]:
    report = {"machine": "w1", "version": "0.0.1", "cpu": "x", "threads": 8, "gpu": "",
              "ram_total_mb": 1024, "disk_free_mb": {"outputs": 10},
              "workers": [{"name": "w1-0", "resource": "cpu", "task_kind": "match",
                           "job_id": "j", "image": "a.tif", "running_s": 2.0}],
              "seconds_per_task": {"match": 1.5}}  # fmt: skip
    return [json.dumps(report).encode()]


# ------------------------------------------------------------------ the targets

TARGETS: Final[dict[str, Target]] = {
    "rpc_text": Target(
        lambda d: parse_rpc_text(_text(d)), (RpcFormatError,), _model_seeds,
        "a vendor _RPC.TXT sidecar"),
    "rpb": Target(
        lambda d: parse_rpb(_text(d)), (RpcFormatError,),
        lambda: [rpc_to_rpb(scene_model()).encode()], "a Maxar .RPB sidecar"),
    "gdal_rpc_metadata": Target(
        lambda d: rpc_from_gdal_metadata(_pairs(d, "=")), (RpcFormatError,), _gdal_md_seeds,
        "GDAL's RPC domain, as any image file can set it"),
    "dimap_rpc": Target(
        lambda d: parse_dimap("RPC_X.XML", d), (RpcFormatError,), lambda: [_dimap_seed()],
        "a Pléiades RPC_*.XML, as the DIMAP writer reads it"),
    "nitf_tres": Target(
        lambda d: nitf_rpc_tres(io.BytesIO(d)), (RpcFormatError,), lambda: [_nitf_seed()],
        "a NITF file's headers, walked to its RPC TREs"),
    "gdal_open": Target(
        _gdal_open, (RasterioError, RpcFormatError), lambda: [_geotiff_seed(), _nitf_seed()],
        "any image file through GDAL, then its RPC and sensor metadata"),
    "nrsc_met": Target(
        lambda d: nrsc_metadata(_text(d)), (), lambda: [b"SatID=C2F\nDateOfPass=01JAN20\n"],
        "a Cartosat *_MET.TXT"),
    "licence_tag": Target(
        lambda d: parse_licence_tag(_text(d)), (),
        lambda: [b'{"provider": "p", "licence": "l", "order_id": "1"}'],
        "a downloaded product's georeg-licence.json"),
    "aoi_geojson": Target(
        lambda d: Aoi.from_bytes(d, "aoi.geojson"), (ValueError,), _aoi_seeds,
        "an operator's AOI GeoJSON"),
    "gcp_csv": Target(_gcps, (ValueError,), _gcp_seeds, "an operator's GCP CSV"),
    "wms_capabilities": Target(
        _service(wms_capabilities, "https://wms.invalid/wms"), (ConnectorError,),
        lambda: [_WMS_SEED], "a WMS GetCapabilities answer"),
    "wmts_capabilities": Target(
        _service(wmts_capabilities, "https://wmts.invalid/wmts"), (ConnectorError,),
        lambda: [_WMTS_SEED], "a WMTS GetCapabilities answer"),
    "arcgis_info": Target(
        _service(arcgis_info, "https://arcgis.invalid/rest/services/x/MapServer"),
        (ConnectorError,),
        lambda: [b'{"spatialReference": {"wkid": 4326}, "maxImageWidth": 4096}'],
        "an ArcGIS REST service description"),
    "service_exception": Target(
        exception_text, (), lambda: [b"<ServiceExceptionReport><ServiceException>x"
                                     b"</ServiceException></ServiceExceptionReport>",
                                     b'{"error": {"message": "x"}}'],
        "a map request answered with an error document"),
    "stac_search": Target(
        _stac, (StacError, ValueError), _stac_seeds, "a STAC API search page"),
    "stac_item": Target(
        _stac_item, (StacError, ValueError),
        lambda: [json.dumps(json.loads(_stac_seeds()[0])["features"][0]).encode()],
        "a STAC item (image search, OneAtlas, workflows)"),
    "node_report": Target(
        _node_report, (ValueError,), _node_seeds, "a worker machine's health report"),
}  # fmt: skip


@functools.cache
def seeds_of(name: str) -> tuple[bytes, ...]:
    """Target ``name``'s seeds, built once (some go through GDAL)."""
    return tuple(TARGETS[name].seeds())


def check(name: str, data: bytes) -> None:
    """Run target ``name`` on ``data``; an error it may raise is swallowed."""
    target = TARGETS[name]
    with contextlib.suppress(*target.expected):
        target.run(data[:MAX_LEN])


def write_seeds(name: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, seed in enumerate(seeds_of(name)):
        (folder / f"seed-{i}").write_bytes(seed)


def _fuzz(name: str, libfuzzer: list[str]) -> None:
    import atheris  # noqa: PLC0415 (Linux only, in the fuzz group: not a test dependency)

    corpus, crashes = Path("fuzz-corpus") / name, Path("fuzz-crashes") / name
    if not corpus.exists():
        write_seeds(name, corpus)
    crashes.mkdir(parents=True, exist_ok=True)

    args = [sys.argv[0], f"-artifact_prefix={crashes}/", f"-max_len={MAX_LEN}",
            "-rss_limit_mb=4096", "-timeout=30", *libfuzzer, str(corpus)]  # fmt: skip
    atheris.instrument_all()  # coverage feedback from every module loaded so far
    atheris.Setup(args, functools.partial(check, name))
    atheris.Fuzz()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    i = argv.index("--") if "--" in argv else len(argv)
    ours, libfuzzer = argv[:i], argv[i + 1 :]
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("target", nargs="?", choices=sorted(TARGETS))
    p.add_argument("--list", action="store_true", help="print the targets and stop")
    args = p.parse_args(ours)
    if args.list or args.target is None:
        for name, t in TARGETS.items():
            print(f"{name:20} {t.doc}")
        return 0
    _fuzz(args.target, libfuzzer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
