"""The JSON report of one registration run (FR-OUT-005; the QA JSON's core), and the
small output helpers the command line and the job workers share."""

from __future__ import annotations

import math
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:  # the report needs no engine at run time
    from numpy.typing import NDArray

    from georeg.geometry.bias import FoldedRpc
    from georeg.geometry.rpc import RpcModel
    from georeg.pipeline import AoiResult, RegisterResult
    from georeg.qa.verify import VerifyResult

#: A folded RPC must project within this of the corrected model (pixels) to be written.
MAX_FOLD_ERROR_PX = 0.01


def writable_rpc(
    model: RpcModel, result: RegisterResult
) -> tuple[FoldedRpc | None, str | None, float | None]:
    """The corrected RPC to write for ``result`` (the vendor's ``model`` with the fitted
    bias folded in), or None with the reason when there is none to write: grades D and F
    get none (FR-OUT-010, reason None), nor does a fit that failed or folds badly. Also
    the fold's error in pixels (None without a fold, or when it is not finite)."""
    from georeg.pipeline import corrected_rpc  # noqa: PLC0415 (the engine, when used)
    from georeg.qa.grade import Grade  # noqa: PLC0415

    if result.grade.grade >= Grade.D:
        return None, None, None
    folded = corrected_rpc(model, result)
    if folded is None:
        return None, "no bias was fitted", None
    fold_px = finite(folded.max_error_px)
    if not folded.max_error_px <= MAX_FOLD_ERROR_PX:
        return None, f"fold is off by {folded.max_error_px:.3g} px", fold_px
    return folded, None, fold_px


def finite(x: float | None) -> float | None:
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
        "ce90_m": finite(v.error.ce90),
        "rmse_m": finite(v.error.rmse),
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
        "ce90_m": finite(g.ce90_m),
        "target_ce90_m": target_m,
        "verified": g.verified,
        "verifier": _check(result.verify),
        "bias": None
        if b is None
        else {"shift_only": result.shift_only, "line": list(b.line), "samp": list(b.samp)},
        "tie_points": result.tie_points,
        "held_out": result.held_out,
        "gsd_m": finite(result.gsd_m),
        "route": result.route,
        "matcher": result.fitted_by,
        # The route's matcher: its family chose the verifier (the joint check uses it too).
        "route_matcher": result.matcher,
        "aoi": _aoi(result.aoi),
        "sensor": _sensor(result),
        "band": list(result.band) if isinstance(result.band, tuple) else result.band,
        "terrain_error_m": finite(result.terrain_error_m),
        "dem_le90_m": finite(result.dem_le90_m),
        "warnings": list(result.warnings),
        "gcps": result.gcps,
        "check_blocks": _blocks(result),
        "tie_sample": _tie_sample(result),
        "tie_stats": _tie_stats(result),
    }


#: The most tie points the QA JSON keeps for the report's coverage map.
TIE_SAMPLE: Final = 2000


def _blocks(result: RegisterResult) -> list[dict[str, Any]] | None:
    """Each measured check block: where it is (lon, lat) and where the corrected RPC put the
    ground there against the orthophoto (east, north, metres); the report's residual
    vectors and predicted-error map."""
    v, at = result.verify, result.check_at
    if v is None or at is None or len(at) != len(v.residuals_m):
        return None
    return [{"lon": float(lon), "lat": float(lat), "east_m": float(e), "north_m": float(n),
             "rejected": bool(r)}
            for (lon, lat), (e, n), r in zip(at, v.residuals_m, v.rejected, strict=True)
            if math.isfinite(e) and math.isfinite(n)]  # fmt: skip


def _tie_fit(result: RegisterResult, n: int) -> tuple[Any, Any]:
    """The fit's ``n`` tie points: which it kept (gave weight), and their residual lengths
    in metres (None when the fit's residuals do not match them row for row)."""
    import numpy as np  # noqa: PLC0415 (the report needs no engine at import)

    r, w = result.tie_residuals_px, result.tie_weights
    kept = np.ones(n, bool) if w is None or len(w) != n else w > 0
    res = None if r is None or len(r) != n else np.hypot(r[:, 0], r[:, 1]) * result.gsd_m
    return kept, res


def _tie_sample(result: RegisterResult) -> list[list[float | bool]] | None:
    """Up to :data:`TIE_SAMPLE` of the fit's tie points, evenly through the list: lon and
    lat to 1e-6 degree (about 10 cm), the residual in metres (to 1 cm; -1 for none) and
    whether the fit kept it: the report's coverage map."""
    t = result.train
    if t is None or not t.count:
        return None
    kept, res = _tie_fit(result, t.count)
    step = max(1, math.ceil(t.count / TIE_SAMPLE))
    out: list[list[float | bool]] = []
    for k in range(0, t.count, step):
        e = None if res is None else finite(round(float(res[k]), 2))
        out.append([round(float(t.lon[k]), 6), round(float(t.lat[k]), 6),
                    -1.0 if e is None else e, bool(kept[k])])  # fmt: skip
    return out


def _tie_stats(result: RegisterResult) -> dict[str, Any] | None:
    """The fit's tie points in numbers: how many and how many it kept, their spread over
    the image (a 4 x 4 grid of the image, and the share their convex hull covers), and
    their residuals in metres (mean, median, RMSE, 90th percentile, largest)."""
    import numpy as np  # noqa: PLC0415

    from georeg.qa.metrics import check_error, coverage  # noqa: PLC0415

    t = result.train
    if t is None or not t.count:
        return None
    kept, res = _tie_fit(result, t.count)
    lines, samps = t.line[kept], t.samp[kept]
    out: dict[str, Any] = {"count": t.count, "kept": int(kept.sum())}
    if lines.size:
        shape = result.size or (math.ceil(lines.max()) + 1, math.ceil(samps.max()) + 1)
        cov = coverage(lines, samps, shape)
        out |= {"cells": cov.cells, "cells_total": cov.total,
                "hull_ratio": round(cov.hull_ratio, 3),
                "grid": np.reshape(cov.counts, (4, 4)).tolist()}  # fmt: skip
    if res is not None:
        e = res[kept]
        e = e[np.isfinite(e)]
        if e.size:
            err = check_error(e, np.zeros_like(e))  # the project's CE90 and RMSE
            out["residual_m"] = {
                "mean": round(float(e.mean()), 3), "median": round(float(np.median(e)), 3),
                "rmse": round(err.rmse, 3), "p90": round(err.ce90, 3),
                "max": round(float(e.max()), 3), "histogram": _histogram(e),
            }  # fmt: skip
    return out


def _histogram(e: Any) -> dict[str, list[float] | list[int]]:
    """Residuals in 12 bins up to their 99th percentile (the last bin takes the rest)."""
    import numpy as np  # noqa: PLC0415

    top = float(np.percentile(e, 99)) or float(e.max()) or 1.0
    edges = np.linspace(0.0, top, 13)
    counts, _ = np.histogram(np.minimum(e, top), bins=edges)
    return {"edges_m": [round(float(x), 3) for x in edges], "counts": counts.tolist()}


def _sensor(result: RegisterResult) -> dict[str, Any]:
    m = result.sensor
    return {
        "satellite": m.satellite,
        "acquired": None if m.acquired is None else m.acquired.isoformat(),
        "off_nadir_deg": finite(m.off_nadir_deg),
        "incidence_deg": finite(m.incidence_deg),
        "sun_elevation_deg": finite(m.sun_elevation_deg),
        "gsd_m": finite(m.gsd_m),
        "bands": None if m.bands is None else list(m.bands),
        "order_id": m.order_id,
        "provider": m.provider,
        "licence": m.licence,
    }


def save_columns(path: Path, columns: dict[str, Any]) -> None:
    """Arrays by name in one .npz file (write it with :func:`atomic_write`)."""
    import numpy as np  # noqa: PLC0415 (the report needs no NumPy at import)

    with path.open("wb") as f:  # np.savez would add .npz to the temporary name
        np.savez(f, **columns)


def load_columns(path: Path) -> dict[str, NDArray[Any]]:
    """The arrays of :func:`save_columns`, with no pickled objects."""
    import numpy as np  # noqa: PLC0415 (the report needs no NumPy at import)

    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def atomic_write[T](path: Path, write: Callable[[Path], T], *, durable: bool = False) -> T:
    """Write through a temporary file, then rename: never a half-written output. With
    ``durable``, the file and the rename are on disk when it returns (a crash keeps it)."""
    # A name of its own: a stale try of the same task may be writing the same file.
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:12]}.tmp")
    try:
        result = write(tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)  # an image copy can be large
        raise
    if durable:
        _fsync(tmp, os.O_RDWR if os.name == "nt" else os.O_RDONLY)
    tmp.replace(path)
    if durable and os.name != "nt":  # Windows syncs a rename with its folder's entry
        _fsync(path.parent, os.O_RDONLY)
    return result


def _fsync(path: Path, flags: int) -> None:
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
