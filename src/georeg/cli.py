"""georeg: register satellite images against an orthophoto.

``georeg register IMAGE ORTHO --dem TILE [TILE ...] --vendor-ce90 M`` runs one image
through the whole chain (orthorectify, match, fit the RPC bias, verify, grade) and writes
a JSON report. With ``--rpc-out`` it also writes the corrected RPC as ``_RPC.TXT`` text,
for grades A to C only. The exit status is 0 for grades A to C, 2 for D and F, and 1 on
errors.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rasterio.errors import RasterioError

from georeg.geometry.bias import AdjustedRpc, fold_bias
from georeg.geometry.height import HeightService
from georeg.parsers.rpc import RpcFormatError, read_rpc, read_rpc_text, rpc_to_text
from georeg.pipeline import (
    RegisterParams,
    RegisterResult,
    footprint_bounds,
    open_image,
    register,
)
from georeg.qa.grade import Grade

#: A folded RPC must project within this of the corrected model (pixels) to be written.
MAX_FOLD_ERROR_PX = 0.01


def _finite(x: float | None) -> float | None:
    """JSON has no NaN or infinity: report them as null."""
    return x if x is not None and math.isfinite(x) else None


def report(image: Path, result: RegisterResult) -> dict[str, Any]:
    """The JSON report of one run."""
    g, v, b = result.grade, result.verify, result.bias
    return {
        "image": image.name,
        "grade": g.grade.name,
        "action": g.action.value,
        "reasons": list(g.reasons),
        "review": g.review,
        "ce90_m": _finite(g.ce90_m),
        "verified": g.verified,
        "verifier": None
        if v is None
        else {
            "family": v.family.value,
            "possible": v.possible,
            "usable_blocks": v.usable,
            "measured_blocks": v.measured,
            "rejected_blocks": v.measured - v.error.n,
            "check_blocks": v.error.n,  # measured and kept: the CE90's sample
            "ce90_m": _finite(v.error.ce90),
            "rmse_m": _finite(v.error.rmse),
        },
        "bias": None
        if b is None
        else {"shift_only": result.shift_only, "line": list(b.line), "samp": list(b.samp)},
        "tie_points": result.tie_points,
        "held_out": result.held_out,
        "gsd_m": _finite(result.gsd_m),
        "route": result.route,
    }


def _positive(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be a positive number, got {text}")
    return value


def cmd_register(args: argparse.Namespace) -> int:
    model = read_rpc_text(args.rpc) if args.rpc else read_rpc(args.image)
    with open_image(args.image) as src:
        bounds = footprint_bounds(src, model)
    heights = HeightService.from_files(args.dem, args.geoid, bounds)
    params = RegisterParams(tile_px=args.tile_px, nodata=args.nodata)
    result = register(args.image, args.ortho, heights, model, vendor_ce90_m=args.vendor_ce90,
                      eros_c=args.eros_c, params=params, route=args.route)  # fmt: skip
    out = report(args.image, result)
    passed = result.grade.grade < Grade.D
    if args.rpc_out and passed and result.bias is not None:
        folded = fold_bias(AdjustedRpc(model, result.bias))
        if not folded.max_error_px <= MAX_FOLD_ERROR_PX:
            raise ValueError(f"corrected RPC fold is off by {folded.max_error_px:.3g} px")
        args.rpc_out.write_text(rpc_to_text(folded.model))
        out["rpc_out"] = {"path": str(args.rpc_out), "fold_error_px": folded.max_error_px}
    text = json.dumps(out, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)
    return 0 if passed else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="georeg", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("register", help="register one image and write a JSON report")
    sp.add_argument("image", type=Path, help="raw image with an RPC (embedded or sidecar)")
    sp.add_argument("ortho", type=Path, help="reference orthophoto (GeoTIFF, projected)")
    sp.add_argument("--dem", type=Path, nargs="+", required=True, help="DEM tiles (WGS 84)")
    sp.add_argument("--geoid", type=Path, help="geoid grid; omit only for ellipsoidal DEMs")
    sp.add_argument("--vendor-ce90", type=_positive, required=True, metavar="M",
                    help="the vendor's stated CE90 for the image, in metres")  # fmt: skip
    sp.add_argument("--rpc", type=Path, help="RPC text file, if not found with the image")
    sp.add_argument("--eros-c", action="store_true", help="EROS C image (F: not registered)")
    sp.add_argument("--route", choices=("auto", "cpu", "gpu"), help="default: GEOREG_ROUTE or auto")
    sp.add_argument("--tile-px", type=int, default=RegisterParams().tile_px)
    sp.add_argument("--nodata", type=float, help="image no-data value")
    sp.add_argument("--out", type=Path, help="write the report here instead of stdout")
    sp.add_argument("--rpc-out", type=Path, metavar="PATH",
                    help="write the corrected RPC (_RPC.TXT text); grades A to C only")  # fmt: skip
    sp.set_defaults(fn=cmd_register)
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
