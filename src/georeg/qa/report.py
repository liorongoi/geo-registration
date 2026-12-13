"""The JSON report of one registration run (FR-OUT-005; the QA JSON's core), and the
small output helpers the command line and the job workers share."""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
    }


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


def atomic_write[T](path: Path, write: Callable[[Path], T]) -> T:
    """Write through a temporary file, then rename: never a half-written output."""
    # A name of its own: a stale try of the same task may be writing the same file.
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:12]}.tmp")
    try:
        result = write(tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)  # an image copy can be large
        raise
    tmp.replace(path)
    return result
