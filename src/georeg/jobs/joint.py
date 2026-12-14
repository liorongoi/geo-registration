"""The joint adjustment of a mission's images (SRS FR-ENG-003): what each image's
``register`` task keeps for it, and the solve its ``adjust`` task runs.

``register`` keeps, in the image's work folder, its vendor RPC, its tie points to the
orthophoto (the control of the block: the ones its own fit used, the check blocks' held
out) and the tie points it found with the images it matches with that overlap it
(:mod:`georeg.pairs`). Once every image has registered or failed, each image's ``adjust``
task solves the block from what the images kept (:func:`georeg.geometry.block.adjust_block`)
and takes its own correction from it. The solve is the same for every image of the job,
so each task runs it rather than waiting on another's: it is a fraction of a second for 50
images.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Final

import numpy as np

from georeg.geometry.bias import BiasFit, BiasOrder, RpcBias
from georeg.geometry.block import BlockFit, BlockImage, Control, adjust_block
from georeg.geometry.rpc import RpcModel
from georeg.pairs import PairTies, block_ties
from georeg.parsers.rpc import read_rpc_text, rpc_to_text
from georeg.pipeline import TiePoints
from georeg.qa.metrics import CE90_PER_SIGMA, LE90_PER_SIGMA
from georeg.qa.report import atomic_write, load_columns, save_columns

#: The image's own report, kept by ``register``: the block takes only images graded A to C.
OWN_REPORT: Final = "own_report.json"
_VENDOR: Final = "vendor_rpc.txt"
_CONTROL: Final = "control.npz"
_META: Final = "joint.json"
_PAIR: Final = "pair_{}.npz"
#: A pair the image left to its partner, whose band order was not yet known.
_LEFT: Final = "left_to_{}"
_GOOD: Final = frozenset("ABC")
#: Changed whenever what the block cache holds changes.
_CACHE_FORMAT: Final = b"block cache 4\0"


@dataclass(frozen=True, slots=True)
class Member:
    """An image of the block, as its ``register`` task kept it."""

    name: str
    model: RpcModel
    control: TiePoints
    #: Tie points held out for the image's check blocks (its grade's check needs the count).
    held: int
    shift_only: bool
    #: The vendor's accuracy, one sigma per image axis, in pixels.
    prior_px: float
    #: The height model's error over the image, one sigma, metres.
    height_sigma_m: float
    #: Tie points with the images it matched with, by image name.
    pairs: dict[str, PairTies]


def keep_member(
    work: Path,
    model: RpcModel,
    control: TiePoints,
    *,
    held: int,
    shift_only: bool,
    vendor_ce90_m: float,
    gsd_m: float,
    dem_le90_m: float,
    relative: bool = False,
) -> None:
    """Keep what the image gives the block in its work folder ``work``; ``relative``: the
    block has no orthophoto (``control`` is then empty)."""
    work.mkdir(parents=True, exist_ok=True)
    atomic_write(work / _VENDOR, lambda p: p.write_text(rpc_to_text(model)))
    columns = {f.name: getattr(control, f.name) for f in fields(TiePoints)}
    atomic_write(work / _CONTROL, lambda p: save_columns(p, columns))
    meta = {
        "held": held,
        "shift_only": shift_only,
        "prior_px": vendor_ce90_m / CE90_PER_SIGMA / gsd_m,
        "height_sigma_m": max(dem_le90_m / LE90_PER_SIGMA, 0.1),
        "relative": relative,
    }
    atomic_write(work / _META, lambda p: p.write_text(json.dumps(meta)))


def clear_member(work: Path) -> None:
    """Remove the image's part of the block (an earlier try's), and its own report. The
    pairs it left to others stay left until it matches them itself: a partner registering
    meanwhile still matches them (if both do, the block takes the pair once)."""
    for name in (OWN_REPORT, _META, _CONTROL, _VENDOR):
        (work / name).unlink(missing_ok=True)
    for old in work.glob(_PAIR.format("*")):
        old.unlink()


def leave_pair(work: Path, other: str) -> None:
    """Leave the pair of the image and ``other`` for ``other`` to match: it is waiting
    for the user to say which of its bands to match."""
    (work / _LEFT.format(other)).touch()


def left_to(work: Path, other: str) -> bool:
    """Whether the image of ``work`` left its pair with ``other`` for ``other`` to match."""
    return (work / _LEFT.format(other)).exists()


def keep_pair(work: Path, other: str, ties: PairTies) -> None:
    """Keep the tie points between the image and ``other``: no longer left to ``other``."""
    columns = {f.name: getattr(ties, f.name) for f in fields(PairTies)}
    atomic_write(work / _PAIR.format(other), lambda p: save_columns(p, columns))
    (work / _LEFT.format(other)).unlink(missing_ok=True)


def member(name: str, work: Path) -> Member | None:
    """The image's part of the block, if it kept one and registered with a grade of A to C
    (an image that failed, or graded D or F, would pull the others), or the block has no
    orthophoto (its images are graded in the adjustment)."""
    if not (work / _META).exists() or not (work / OWN_REPORT).exists():
        return None  # no fit, or the register task did not finish
    meta = json.loads((work / _META).read_text())
    if not meta["relative"] and json.loads((work / OWN_REPORT).read_text())["grade"] not in _GOOD:
        return None
    control = TiePoints(**load_columns(work / _CONTROL))
    prefix, suffix = _PAIR.split("{}")
    pairs = {p.name[len(prefix) : -len(suffix)]: PairTies(**load_columns(p))
             for p in work.glob(_PAIR.format("*"))}  # fmt: skip
    return Member(name, read_rpc_text(work / _VENDOR), control, int(meta["held"]),
                  bool(meta["shift_only"]), float(meta["prior_px"]),
                  float(meta["height_sigma_m"]), pairs)  # fmt: skip


def members(work_of: dict[str, Path]) -> list[Member]:
    """The block: every image, in mission order (``work_of``: its work folder), that can
    join it (see :func:`member`)."""
    return [m for name, work in work_of.items() if (m := member(name, work)) is not None]


@dataclass(frozen=True, slots=True)
class JointResult:
    fit: BlockFit
    #: The block's images, in its order, and their control point counts.
    names: tuple[str, ...]
    counts: tuple[int, ...]
    tie_points: int
    #: Per tie sighting (``fit.tie_residuals`` order): its image (index into ``names``),
    #: line and sample.
    tie_image: np.ndarray
    tie_line: np.ndarray
    tie_samp: np.ndarray

    def image_fit(self, name: str) -> BiasFit:
        """The block's correction of image ``name``, as a fit of its control."""
        k = self.names.index(name)
        start = sum(self.counts[:k])
        mine = slice(start, start + self.counts[k])
        f = self.fit
        return BiasFit(f.biases[k], f.control_residuals[mine], f.control_weights[mine],
                       float(f.rmse_px[k]))  # fmt: skip

    def tie_fit(self, name: str) -> tuple[BiasFit, np.ndarray, np.ndarray]:
        """The block's correction of image ``name`` as a fit of its tie sightings, and
        where they are in the image (line, sample)."""
        k = self.names.index(name)
        mine = self.tie_image == k
        f = self.fit
        return (BiasFit(f.biases[k], f.tie_residuals[mine], f.tie_weights[mine],
                        float(f.rmse_px[k])), self.tie_line[mine], self.tie_samp[mine])  # fmt: skip


def solve(block: Sequence[Member], *, huber_px: float) -> JointResult | None:
    """The joint adjustment of ``block``; None when no two of its images are tied (each
    image's own fit is then the answer). ValueError when the block cannot be solved."""
    index = {m.name: k for k, m in enumerate(block)}
    # Each pair once: both its images can hold it (one matched it after the other's band
    # answer, then the other's register task was tried again and matched it too).
    pairs: list[tuple[int, int, PairTies]] = []
    seen: set[frozenset[str]] = set()
    for m in block:
        for o, t in m.pairs.items():
            if o in index and t.count and (key := frozenset((m.name, o))) not in seen:
                seen.add(key)
                pairs.append((index[m.name], index[o], t))
    if not pairs:
        return None
    sigma = float(np.median([m.height_sigma_m for m in block]))
    ties = block_ties(pairs, sigma)
    counts = [m.control.count for m in block]
    cat = np.concatenate
    control = Control(
        np.repeat(np.arange(len(block)), counts),
        *(cat([getattr(m.control, c) for m in block]) for c in ("lon", "lat", "height",
                                                                "line", "samp", "score")),
    )  # fmt: skip
    images = [BlockImage(m.model, BiasOrder.SHIFT if m.shift_only else BiasOrder.AFFINE,
                         m.prior_px if math.isfinite(m.prior_px) else None)
              for m in block]  # fmt: skip
    fit = adjust_block(images, control, ties, huber_px=huber_px)
    return JointResult(fit, tuple(index), tuple(counts), int(ties.lon.size), ties.image,
                       ties.line, ties.samp)  # fmt: skip


def solve_once(work_of: dict[str, Path], cache: Path, *, huber_px: float) -> JointResult | None:
    """:func:`solve` of the block the images in ``work_of`` form, done once per job: the
    first ``adjust`` task to get here keeps the result in ``cache`` (a folder), and the
    others read it. The result is keyed by which images kept their part and when, so a
    re-run of some images solves again."""
    key = _key(work_of)
    meta, arrays = cache / "block.json", cache / "block.npz"
    if meta.exists() and arrays.exists():
        kept = json.loads(meta.read_text())
        if kept["key"] == key:
            return _read_result(kept, load_columns(arrays))
    result = solve(members(work_of), huber_px=huber_px)
    if result is not None:
        cache.mkdir(parents=True, exist_ok=True)
        f = result.fit
        columns = {"biases": np.array([[b.line, b.samp] for b in f.biases]), "ground": f.ground,
                   "control_residuals": f.control_residuals, "tie_residuals": f.tie_residuals,
                   "control_weights": f.control_weights, "tie_weights": f.tie_weights,
                   "rmse_px": f.rmse_px, "tie_image": result.tie_image,
                   "tie_line": result.tie_line, "tie_samp": result.tie_samp}  # fmt: skip
        atomic_write(
            arrays, lambda p: save_columns(p, columns)
        )  # before the key that vouches for it
        doc = {"key": key, "names": result.names, "counts": result.counts,
               "tie_points": result.tie_points, "iterations": f.iterations,
               "last_step_px": f.last_step_px, "converged": f.converged}  # fmt: skip
        atomic_write(meta, lambda p: p.write_text(json.dumps(doc)))
    return result


def _key(work_of: dict[str, Path]) -> str:
    """Which images can join the block, and when each kept its part; and the cache's
    format, so a cache an earlier version wrote is solved again."""
    h = hashlib.sha256(_CACHE_FORMAT)
    for name, work in work_of.items():
        with contextlib.suppress(FileNotFoundError):
            st = (work / OWN_REPORT).stat()
            h.update(f"{name}\0{st.st_mtime_ns}\0{st.st_size}\0".encode())
    return h.hexdigest()


def _read_result(doc: dict[str, Any], a: dict[str, np.ndarray]) -> JointResult:
    biases = tuple(RpcBias(tuple(b[0]), tuple(b[1])) for b in a["biases"].tolist())
    fit = BlockFit(biases, a["ground"], a["control_residuals"], a["tie_residuals"],
                   a["control_weights"], a["tie_weights"], a["rmse_px"], int(doc["iterations"]),
                   float(doc["last_step_px"]), bool(doc["converged"]))  # fmt: skip
    return JointResult(fit, tuple(doc["names"]), tuple(doc["counts"]), int(doc["tie_points"]),
                       a["tie_image"], a["tie_line"], a["tie_samp"])  # fmt: skip
