"""The joint adjustment of a mission's images (SRS FR-ENG-003): what each image's
``register`` task keeps for it, and the solve its ``adjust`` task runs.

``register`` keeps, in the image's work folder, its vendor RPC, its tie points to the
orthophoto (the control of the block: the ones its own fit used, the check blocks' held
out) and the tie points it found with each later image of the mission that overlaps it
(:mod:`georeg.pairs`). Once every image has registered or failed, each image's ``adjust``
task solves the block from what the images kept (:func:`georeg.geometry.block.adjust_block`)
and takes its own correction from it. The solve is the same for every image of the job,
so each task runs it rather than waiting on another's: it is a fraction of a second for 50
images.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Final

import numpy as np

from georeg.geometry.bias import BiasFit, BiasOrder
from georeg.geometry.block import BlockFit, BlockImage, Control, adjust_block
from georeg.geometry.rpc import RpcModel
from georeg.pairs import PairTies, block_ties
from georeg.parsers.rpc import read_rpc_text, rpc_to_text
from georeg.pipeline import TiePoints
from georeg.qa.metrics import CE90_PER_SIGMA
from georeg.qa.report import atomic_write

#: The image's own report, kept by ``register``: the block takes only images graded A to C.
OWN_REPORT: Final = "own_report.json"
_VENDOR: Final = "vendor_rpc.txt"
_CONTROL: Final = "control.npz"
_META: Final = "joint.json"
_PAIR: Final = "pair_{}.npz"
#: The control columns kept (the rest of :class:`TiePoints` is not needed for the solve).
_COLUMNS: Final = ("lon", "lat", "height", "line", "samp", "map_x", "map_y", "score")
_GOOD: Final = frozenset("ABC")
#: LE90 over one sigma of a normal error.
_LE90_PER_SIGMA: Final = 1.645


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
    #: Tie points with later images of the mission, by image name.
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
) -> None:
    """Keep what the image gives the block in its work folder ``work``."""
    work.mkdir(parents=True, exist_ok=True)
    atomic_write(work / _VENDOR, lambda p: p.write_text(rpc_to_text(model)))
    columns = {c: getattr(control, c) for c in _COLUMNS}
    atomic_write(work / _CONTROL, lambda p: _save(p, columns))
    meta = {
        "held": held,
        "shift_only": shift_only,
        "prior_px": vendor_ce90_m / CE90_PER_SIGMA / gsd_m,
        "height_sigma_m": max(dem_le90_m / _LE90_PER_SIGMA, 0.1),
    }
    atomic_write(work / _META, lambda p: p.write_text(json.dumps(meta)))


def clear_member(work: Path) -> None:
    """Remove the image's part of the block (an earlier try's), and its own report."""
    for name in (OWN_REPORT, _META, _CONTROL, _VENDOR):
        (work / name).unlink(missing_ok=True)
    for old in work.glob(_PAIR.format("*")):
        old.unlink()


def keep_pair(work: Path, other: str, ties: PairTies) -> None:
    """Keep the tie points between the image and ``other``, a later image."""
    columns = {f.name: getattr(ties, f.name) for f in fields(PairTies)}
    atomic_write(work / _PAIR.format(other), lambda p: _save(p, columns))


def _save(path: Path, columns: dict[str, Any]) -> None:
    with path.open("wb") as f:  # np.savez would add .npz to the temporary name
        np.savez(f, **columns)


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def members(work_of: dict[str, Path]) -> list[Member]:
    """The block: every image, in mission order (``work_of``: its work folder), that kept
    its part and registered with a grade of A to C, with its tie points to the other
    members. (An image that failed, or graded D or F, would pull the others.)"""
    out: list[Member] = []
    for name, work in work_of.items():
        if not (work / _META).exists() or not (work / OWN_REPORT).exists():
            continue  # no fit, or the register task did not finish
        if json.loads((work / OWN_REPORT).read_text())["grade"] not in _GOOD:
            continue
        meta = json.loads((work / _META).read_text())
        cols = _load(work / _CONTROL)
        control = TiePoints(**{c: cols[c] for c in _COLUMNS})
        pairs = {other: PairTies(**_load(path))
                 for other in work_of if (path := work / _PAIR.format(other)).exists()}  # fmt: skip
        out.append(Member(name, read_rpc_text(work / _VENDOR), control, int(meta["held"]),
                          bool(meta["shift_only"]), float(meta["prior_px"]),
                          float(meta["height_sigma_m"]), pairs))  # fmt: skip
    return out


@dataclass(frozen=True, slots=True)
class JointResult:
    fit: BlockFit
    #: The block's images, in its order, and their control point counts.
    names: tuple[str, ...]
    counts: tuple[int, ...]
    tie_points: int

    def image_fit(self, name: str) -> BiasFit:
        """The block's correction of image ``name``, as a fit of its control."""
        k = self.names.index(name)
        start = sum(self.counts[:k])
        mine = slice(start, start + self.counts[k])
        f = self.fit
        return BiasFit(f.biases[k], f.control_residuals[mine], f.control_weights[mine],
                       float(f.rmse_px[k]))  # fmt: skip


def solve(block: Sequence[Member], *, huber_px: float) -> JointResult | None:
    """The joint adjustment of ``block``; None when no two of its images are tied (each
    image's own fit is then the answer). ValueError when the block cannot be solved."""
    index = {m.name: k for k, m in enumerate(block)}
    pairs = [(index[m.name], index[o], t) for m in block for o, t in m.pairs.items()
             if o in index and t.count]  # fmt: skip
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
    return JointResult(fit, tuple(index), tuple(counts), int(ties.lon.size))
