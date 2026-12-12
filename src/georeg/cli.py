"""georeg: register satellite images against an orthophoto.

``georeg register IMAGE ORTHO --dem TILE [TILE ...] --vendor-ce90 M`` runs one image
through the whole chain (orthorectify, match, fit the RPC bias, verify, grade) and writes
a JSON report. With ``--rpc-out`` it also writes the corrected RPC, in the format its file
name says (``_RPC.TXT`` or ``.rpc`` text, ``.RPB``, a GeoTIFF or NITF copy of the image, or
a copy of its DIMAP ``RPC_*.XML``;
see :mod:`georeg.parsers.rpc_write`), for grades A to C only (removing any older file
there otherwise). The exit status is 0 for grades A to C, 2 for D and F, and 1 on errors,
including a corrected RPC that was asked for but could not be written.

``georeg serve [--dsn USER@HOST:PORT/DB]`` runs the coordinator's job API on this machine,
over the PostgreSQL queue (password from ``PGPASSWORD``) or, without ``--dsn``, an
in-memory queue that a restart empties.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rasterio.errors import RasterioError

from georeg.aoi import Aoi, RpcScope
from georeg.geometry.height import HeightService
from georeg.geometry.ortho import Band
from georeg.geometry.rpc import RpcModel
from georeg.parsers.metadata import image_band, read_metadata
from georeg.parsers.rpc import RpcFormatError, open_image, read_rpc, read_rpc_text
from georeg.parsers.rpc_write import IMAGE_COPY, check_image_copy, format_for, write_rpc
from georeg.pipeline import (
    AoiResult,
    RegisterParams,
    RegisterResult,
    corrected_rpc,
    footprint_bounds,
    register,
    write_crop,
)
from georeg.qa.grade import TARGET_RANGE_M, Grade, GradeParams
from georeg.qa.verify import VerifyParams, VerifyResult

#: A folded RPC must project within this of the corrected model (pixels) to be written.
MAX_FOLD_ERROR_PX = 0.01


def _finite(x: float | None) -> float | None:
    """JSON has no NaN or infinity: report them as null."""
    return x if x is not None and math.isfinite(x) else None


def _check(v: VerifyResult | None) -> dict[str, Any] | None:
    """The report entry of an independent check."""
    if v is None:
        return None
    return {
        "family": v.family.value,
        "possible": v.possible,
        "usable_blocks": v.usable,
        "measured_blocks": v.measured,
        "rejected_blocks": v.measured - v.error.n,
        "check_blocks": v.error.n,  # measured and kept: the CE90's sample
        "ce90_m": _finite(v.error.ce90),
        "rmse_m": _finite(v.error.rmse),
    }


def _aoi(a: AoiResult | None) -> dict[str, Any] | None:
    if a is None:
        return None
    return {
        "scope": a.scope.value,
        "tie_points": a.tie_points,
        "inside": _check(a.inside),
        "outside": _check(a.outside),
        "crop": None
        if a.crop is None
        else dict(zip(("row0", "col0", "rows", "cols"), a.crop, strict=True)),
    }


def report(image: Path, result: RegisterResult, target_m: float) -> dict[str, Any]:
    """The JSON report of one run against the mission's CE90 target ``target_m``."""
    g, b = result.grade, result.bias
    return {
        "image": image.name,
        "grade": g.grade.name,
        "action": g.action.value,
        "reasons": list(g.reasons),
        "review": g.review,
        "ce90_m": _finite(g.ce90_m),
        "target_ce90_m": target_m,
        "verified": g.verified,
        "verifier": _check(result.verify),
        "bias": None
        if b is None
        else {"shift_only": result.shift_only, "line": list(b.line), "samp": list(b.samp)},
        "tie_points": result.tie_points,
        "held_out": result.held_out,
        "gsd_m": _finite(result.gsd_m),
        "route": result.route,
        "matcher": result.matcher,
        "aoi": _aoi(result.aoi),
        "sensor": _sensor(result),
        "band": list(result.band) if isinstance(result.band, tuple) else result.band,
        "terrain_error_m": _finite(result.terrain_error_m),
        "dem_le90_m": _finite(result.dem_le90_m),
        "warnings": list(result.warnings),
    }


def _sensor(result: RegisterResult) -> dict[str, Any]:
    m = result.sensor
    return {
        "satellite": m.satellite,
        "acquired": None if m.acquired is None else m.acquired.isoformat(),
        "off_nadir_deg": _finite(m.off_nadir_deg),
        "incidence_deg": _finite(m.incidence_deg),
        "sun_elevation_deg": _finite(m.sun_elevation_deg),
        "gsd_m": _finite(m.gsd_m),
        "bands": None if m.bands is None else list(m.bands),
    }


def _target(text: str) -> float:
    value = _positive(text)
    low, high = TARGET_RANGE_M
    if not low <= value <= high:
        raise argparse.ArgumentTypeError(
            f"the mission's CE90 target is {low:g} to {high:g} m, got {text}"
        )
    return value


def _positive(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be a positive number, got {text}")
    return value


def _bands(text: str) -> Band:
    try:
        values = tuple(int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"bands are 1-based integers, got {text}") from None
    if len(values) not in {1, 3} or min(values) < 1:
        raise argparse.ArgumentTypeError(f"give one band or three (R,G,B), got {text}")
    return values[0] if len(values) == 1 else (values[0], values[1], values[2])


def _input_files(args: argparse.Namespace) -> list[Path]:
    """The input files that exist, with every file GDAL reads with the image (its RPC
    sidecar, DIMAP ``RPC_*.XML``, vendor metadata)."""
    given = (args.image, args.rpc, args.ortho, *args.dem, args.geoid)
    inputs = [p for p in given if p is not None and p.exists()]
    if args.image.exists():
        with open_image(args.image) as src:
            inputs += [Path(f) for f in src.files]
    return inputs


def cmd_register(args: argparse.Namespace) -> int:
    inputs = _input_files(args)
    outputs = [p for p in (args.rpc_out, args.crop_out) if p is not None]
    for o in outputs:
        # samefile, not path equality: macOS and Windows file names ignore case.
        if o.exists() and any(o.samefile(p) for p in inputs):
            raise ValueError("--rpc-out and --crop-out must not overwrite an input file")
    written = [p.resolve() for p in (*outputs, args.out) if p is not None]
    if len(set(written)) < len(written):
        raise ValueError("--rpc-out, --crop-out and --out must be different files")
    if args.crop_out and args.rpc_scope != RpcScope.AOI:
        raise ValueError("--crop-out goes with --rpc-scope aoi")
    fmt = format_for(args.rpc_out) if args.rpc_out else None
    if fmt in IMAGE_COPY:
        if args.rpc_scope == RpcScope.AOI:
            raise ValueError("scope aoi: the image carrying the RPC is the crop (--crop-out); "
                             "give --rpc-out a .txt, .rpc or .rpb name")  # fmt: skip
        check_image_copy(fmt, args.image)  # before the run, not after it
    aoi = Aoi.parse(args.aoi) if args.aoi else None
    for o in outputs:
        # Whatever happens next, no earlier run's output stays there looking current.
        o.unlink(missing_ok=True)
    model = read_rpc_text(args.rpc) if args.rpc else read_rpc(args.image)
    with open_image(args.image) as src:
        # Chosen (or refused) here, before the DEM is loaded; register then uses it.
        band = image_band(src.count, read_metadata(src), args.bands)
        bounds = footprint_bounds(src, model)
    heights = HeightService.from_files(args.dem, args.geoid, bounds)
    params = RegisterParams(tile_px=args.tile_px, nodata=args.nodata, scope=args.rpc_scope,
                            aoi_falloff=args.aoi_falloff, band=band,
                            dem_le90_m=args.dem_le90,
                            grade=GradeParams(target_m=args.target_ce90),
                            # The verifier never calls a residual within the target false.
                            verify=VerifyParams(outlier_floor_m=args.target_ce90))  # fmt: skip
    result = register(args.image, args.ortho, heights, model, vendor_ce90_m=args.vendor_ce90,
                      eros_c=args.eros_c, params=params, route=args.route,
                      matcher=args.matcher, aoi=aoi)  # fmt: skip
    out = report(args.image, result, args.target_ce90)
    passed = result.grade.grade < Grade.D
    status = 0 if passed else 2
    if outputs:
        out["rpc_out"] = _write_outputs(args, model, result) if passed else None
        if passed and out["rpc_out"]["error"] is not None:
            status = 1  # asked for a corrected RPC and did not get one
    text = json.dumps(out, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)
    return status


def _atomic[T](path: Path, write: Callable[[Path], T]) -> T:
    """Write through a temporary file, then rename: never a half-written output."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        result = write(tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)  # an image copy can be large
        raise
    tmp.replace(path)
    return result


def _write_outputs(
    args: argparse.Namespace, model: RpcModel, result: RegisterResult
) -> dict[str, Any]:
    """Write the corrected RPC (and, for scope ``aoi``, the cropped image carrying it);
    the report's ``rpc_out`` entry. ``error`` is None when everything asked was written."""
    entry: dict[str, Any] = {
        "path": None,
        "crop_path": None,
        "format": None,
        "format_error_px": None,
        "fold_error_px": None,
        "review": result.grade.review,
        "shift_only": result.shift_only,
        "error": None,
    }
    folded = corrected_rpc(model, result)
    if folded is None:
        entry["error"] = "no bias was fitted"
        return entry
    crop = result.aoi.crop if result.aoi is not None else None
    entry["fold_error_px"] = _finite(folded.max_error_px)
    if not folded.max_error_px <= MAX_FOLD_ERROR_PX:
        entry["error"] = f"fold is off by {folded.max_error_px:.3g} px"
        return entry
    if args.rpc_out:
        fmt = format_for(args.rpc_out)
        try:
            error = _atomic(args.rpc_out, lambda p: write_rpc(folded.model, p, args.image, fmt))
        except (RpcFormatError, OSError) as e:  # the run's report still goes out
            entry["error"] = f"{type(e).__name__}: {e}" if isinstance(e, OSError) else str(e)
            return entry
        entry["path"] = str(args.rpc_out)
        entry["format"] = str(fmt)
        entry["format_error_px"] = error
    if args.crop_out and crop is not None:
        _atomic(args.crop_out, lambda p: write_crop(args.image, p, crop, folded.model,
                                                    nodata=args.nodata))  # fmt: skip
        entry["crop_path"] = str(args.crop_out)
    return entry


def cmd_serve(args: argparse.Namespace) -> int:
    from georeg.coordinator.api import check_local, serve  # noqa: PLC0415 (server only)
    from georeg.jobs import MemoryOrchestrator, Orchestrator  # noqa: PLC0415

    check_local(args.host)  # before connecting to anything
    orchestrator: Orchestrator
    if args.dsn:
        import pg8000.exceptions  # noqa: PLC0415

        from georeg.jobs.postgres import (  # noqa: PLC0415
            PostgresOrchestrator,
            connect_from_dsn,
        )

        connect = connect_from_dsn(args.dsn, os.environ.get("PGPASSWORD"))
        try:
            orchestrator = PostgresOrchestrator(connect, schema=args.schema)
        except pg8000.exceptions.Error as exc:
            raise ValueError(f"cannot open the queue at {args.dsn}: {exc}") from exc
    else:
        print("warning: no --dsn: the queue is in memory and a restart empties it",
              file=sys.stderr)  # fmt: skip
        orchestrator = MemoryOrchestrator()
    serve(orchestrator, args.host, args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="georeg", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("register", help="register one image and write a JSON report")
    sp.add_argument("image", type=Path, help="raw image with an RPC (embedded or sidecar)")
    sp.add_argument("ortho", type=Path, help="reference orthophoto (GeoTIFF, projected)")
    sp.add_argument("--dem", type=Path, nargs="+", required=True, help="DEM tiles (WGS 84)")
    sp.add_argument("--geoid", type=Path, help="geoid grid; omit only for ellipsoidal DEMs")
    sp.add_argument("--dem-le90", type=_positive, default=RegisterParams().dem_le90_m,
                    metavar="M", help="DEM height error, LE90 (m); default: GLO-30's")  # fmt: skip
    sp.add_argument("--target-ce90", type=_target, default=GradeParams().target_m,
                    metavar="M", help="the mission's accuracy gate: CE90 against the "
                    "orthophoto, in metres, from 3 to 10 (as 3, 5 or 10); default: 3")  # fmt: skip
    sp.add_argument("--vendor-ce90", type=_positive, required=True, metavar="M",
                    help="the vendor's stated CE90 for the image, in metres")  # fmt: skip
    sp.add_argument("--rpc", type=Path, help="RPC text file, if not found with the image")
    sp.add_argument("--eros-c", action="store_true", help="EROS C image (F: not registered)")
    sp.add_argument("--route", choices=("auto", "cpu", "gpu"), help="default: GEOREG_ROUTE or auto")
    sp.add_argument("--matcher", help="the route's matcher (CPU: cfog, sift); "
                    "default: GEOREG_MATCHER, or the route's first with its fallback "
                    "tried when it grades D or F")  # fmt: skip
    sp.add_argument("--tile-px", type=int, default=RegisterParams().tile_px)
    sp.add_argument("--nodata", type=float, help="image no-data value")
    sp.add_argument(
        "--bands",
        type=_bands,
        metavar="N|R,G,B",
        help="image band to match (1-based), or the red, green and blue bands of a "
        "colour (pan-sharpened) image; default: from the file and its metadata",
    )
    sp.add_argument("--out", type=Path, help="write the report here instead of stdout")
    sp.add_argument(
        "--rpc-out",
        type=Path,
        metavar="PATH",
        help="write the corrected RPC, as its name says: _RPC.TXT or .rpc text, .RPB, or a "
        "copy of a GeoTIFF (.tif) or NITF (.ntf) image or of its DIMAP RPC_*.XML (.xml); "
        "grades A to C only. Scope aoi: "
        "the RPC of the cropped image (see --crop-out), not of the input image",
    )
    sp.add_argument(
        "--aoi",
        metavar="AOI",
        help="area of interest: a GeoJSON polygon file or lon0,lat0,lon1,lat1",
    )
    sp.add_argument(
        "--rpc-scope",
        choices=[s.value for s in RpcScope],
        default="image",
        help="image: fit the whole image; aoi: fit and output for the AOI only "
        "(a cropped image and its RPC); aoi-focus: favour the AOI, output "
        "for the whole image",
    )
    sp.add_argument(
        "--aoi-falloff",
        type=float,
        default=RegisterParams().aoi_falloff,
        metavar="W",
        help="aoi-focus: fit weight one AOI width outside the AOI",
    )
    sp.add_argument("--crop-out", type=Path, metavar="PATH",
                    help="scope aoi: write the cropped AOI image (GeoTIFF with RPC)")  # fmt: skip
    sp.set_defaults(fn=cmd_register)

    sp = sub.add_parser("serve", help="run the job API on this machine")
    sp.add_argument(
        "--dsn",
        metavar="USER@HOST:PORT/DB",
        help="the PostgreSQL queue (password from PGPASSWORD); default: in memory",
    )
    sp.add_argument("--schema", default="georeg_jobs", help="the queue's schema")
    sp.add_argument("--host", default="127.0.0.1",
                    help="this machine's own address only, until sign-in (Phase 3)")  # fmt: skip
    sp.add_argument("--port", type=int, default=8000)
    sp.set_defaults(fn=cmd_serve)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except (RpcFormatError, RasterioError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
