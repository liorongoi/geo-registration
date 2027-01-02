"""The task handlers that run a mission's images (:mod:`georeg.jobs.mission`).

``register`` runs the Phase 1 chain on one image (:func:`georeg.pipeline.register`) and
keeps its report and, for grades A to C, the corrected RPC in the job's work folder,
``<output>/<job id>/.work/<image>/``. ``export`` then writes the image's outputs to
``<output>/<job id>/<image>/`` (FR-OUT-004, FR-OUT-010):

* for grades A to C, the corrected RPC twice: in the supplier's format and file name when
  it came in a sidecar (``.RPB``, ``_RPC.TXT``, DIMAP ``RPC_*.XML``), and as a standard
  ``<image>.RPB``; an RPC embedded in a GeoTIFF or NITF goes in the ``.RPB`` and in a copy
  of the image, ``<image>.tif`` or ``<image>.ntf``, that carries it as the supplier's did;
* for grades A to C, when the mission asks for it, ``<image>_ortho.tif``: the image
  orthorectified with its corrected RPC (:mod:`georeg.geometry.ortho_export`);
* for every grade, the QA JSON ``<image>_qa.json``: the run's report, the files written and
  the job's provenance.

In a joint mission ``register`` also exports the image as soon as its own fit is graded
(Lior, 13 Dec), to ``<image>/provisional/``: the corrected RPC files and the QA JSON (with
``"provisional": true``), not the image copy or the orthophoto. The final ``export``,
after the joint adjustment, removes that folder once its own outputs are written.

Every file is written through a temporary file and renamed, so a stopped or failed task
never leaves a half-written output. An image copy or orthophoto that cannot be made is
recorded in the QA JSON with the reason; the RPC files and the QA JSON are still written.
Input errors (a missing root, an unreadable RPC, an unknown matcher or CRS) fail the image
for good; anything else is tried again.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import logging
import shutil
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from rasterio.io import DatasetReader

import georeg
from georeg.aoi import Aoi, RpcScope
from georeg.audit import AuditLog, NullAuditLog, worker_actor
from georeg.compute import ComputeDevice, select_device
from georeg.gcp import Gcps, read_gcps
from georeg.geometry.height import HeightService
from georeg.geometry.ortho import Band
from georeg.geometry.ortho_export import OrthoOutput, target_crs, write_ortho
from georeg.geometry.rpc import RpcModel
from georeg.jobs.joint import (
    OWN_REPORT,
    clear_member,
    keep_member,
    keep_pair,
    leave_pair,
    left_to,
    member,
    solve_once,
)
from georeg.jobs.mission import (
    ADJUST,
    EXPORT,
    MATCH,
    REGISTER,
    Mission,
    MissionArea,
    MissionImage,
    OrthoExport,
    licence_tag,
)
from georeg.jobs.model import MAX_OPTIONS, PROVISIONAL, Ask, Lease, Resource
from georeg.jobs.orchestrator import WorkerQueue
from georeg.jobs.storage import StorageRoots
from georeg.jobs.worker import Handler, NeedsAnswerError, PermanentTaskError, TaskContext
from georeg.matching.route import JobRoute, choose_route
from georeg.pairs import PairImage, match_pair, pair_grid
from georeg.parsers.metadata import (
    BandError,
    UnknownBandsError,
    band_choices,
    image_band,
    parse_band,
    read_metadata,
)
from georeg.parsers.rpc import (
    RpcFormatError,
    find_sidecar,
    open_image,
    read_rpc,
    read_rpc_text,
    rpc_to_text,
)
from georeg.parsers.rpc_dimap import RPC_XML_NAME
from georeg.parsers.rpc_write import IMAGE_COPY, RpcFormat, check_image_copy, format_for, write_rpc
from georeg.pipeline import (
    NO_REDUNDANCY,
    RegisterParams,
    RegisterResult,
    TiePoints,
    footprint_heights,
    match_batch,
    prepare,
    register,
    regrade,
    relative,
    scene_dem_le90_m,
    write_crop,
)
from georeg.qa import pdf
from georeg.qa.grade import Grade, GradeParams
from georeg.qa.report import atomic_write, report, writable_rpc
from georeg.qa.verify import VerifyParams
from georeg.settings import OrthoDefaults

#: Missions kept parsed per worker (a worker runs one or two jobs at a time).
_CACHED_MISSIONS: Final = 16
_log = logging.getLogger(__name__)
#: The ends of sidecar names GDAL reads an RPC from: .RPB, _RPC.TXT, KOMPSAT and EROS .RPC
#: (other .txt files, such as Maxar's README, are not RPCs).
_SIDECAR_ENDS: Final = (".rpb", "_rpc.txt", ".rpc")
_WORK: Final = ".work"
#: Where the job's joint adjustment is kept, in the work folder (no image is named so: an
#: image's name starts with a letter, a digit or "_").
_BLOCK: Final = ".block"


def native_rpc(image: Path, sidecar: Path | None) -> tuple[str, RpcFormat] | None:
    """The file name and format the supplier delivered ``image``'s RPC in, when it is a
    file of its own (``sidecar`` if given, else one found with the image, as
    :func:`~georeg.parsers.rpc.read_rpc` finds it); None when the RPC is embedded in the
    image."""
    if sidecar is None:
        with open_image(image) as src:
            found = [Path(f) for f in src.files[1:]]
        sidecar = next((f for f in found if f.name.lower().endswith(_SIDECAR_ENDS)
                        or RPC_XML_NAME.match(f.name)), None) or find_sidecar(image)  # fmt: skip
    return None if sidecar is None else (sidecar.name, format_for(sidecar))


#: The key of the question on a multi-band image's colours.
BANDS: Final = "bands"


def bands_question(count: int, unusable: str | None = None) -> Ask:
    """The question for an image of ``count`` bands whose colours are not known (asked
    again, saying why, after an ``unusable`` answer)."""
    options, suggestion = band_choices(count, MAX_OPTIONS)
    text = (f"The image has {count} bands, and neither the file nor its metadata says which "
            "are red, green and blue. Which bands should be matched? Give the red, green "
            "and blue band numbers (for example 3,2,1), or one band.")  # fmt: skip
    if unusable is not None:
        text = f"The answer {unusable!r} cannot be used. {text}"
    return Ask(BANDS, text, options, suggestion, json.dumps({"bands": count}), free=True)


def _device(ctx: TaskContext) -> ComputeDevice:
    """The device a task runs on: the CPU for a CPU worker (it may have taken a
    GPU-preferred task while no GPU was on line), a GPU worker's own GPU on a machine with
    several, else the machine's best."""
    return select_device("cpu" if ctx.resource is Resource.CPU else ctx.device)


def _input_errors_final(handler: Handler) -> Handler:
    """``handler``, with input errors (a value it cannot use, a root this machine lacks, an
    image not in the mission) failing the image for good: another try gives the same."""

    @functools.wraps(handler)
    def run(ctx: TaskContext) -> None:
        try:
            handler(ctx)
        except (ValueError, KeyError) as exc:
            raise PermanentTaskError(f"{type(exc).__name__}: {exc}") from exc

    return run


def _reads(m: Mission, unit: str) -> list[str]:
    """What a task of ``unit`` reads in its job's folder: its work folder and its image's
    (the tile batches' tie points), or in a joint mission every image's (the block); and its
    output folder (an earlier try's, the provisional export)."""
    image = m.unit(unit).image.name
    work = [_WORK] if m.joint else list(dict.fromkeys((f"{_WORK}/{unit}", f"{_WORK}/{image}")))
    return [*work, unit]


def _params(m: Mission, band: Band | None = None) -> RegisterParams:
    """The registration settings of the mission's images (and its AOI scope)."""
    target = m.target_ce90_m
    scope = RpcScope.IMAGE if m.aoi is None else RpcScope(m.aoi.scope)
    return RegisterParams(band=band, grade=GradeParams(target_m=target),
                          verify=VerifyParams(outlier_floor_m=target), scope=scope)  # fmt: skip


def _pairs_of(images: Sequence[MissionImage], img: MissionImage) -> list[MissionImage]:
    """The images ``img`` matches with: of every pair of the mission's images, one image
    matches the other, and each image takes about half the others (the next ones in the
    mission, wrapping round), so no register task carries most of the pairs while the
    adjustment waits for every image."""
    n, i = len(images), images.index(img)
    out = []
    for d in range(1, n // 2 + 1):
        j = (i + d) % n
        if 2 * d < n or i < j:  # with an even count the opposite image is matched once
            out.append(images[j])
    return out


def _matched_by(images: Sequence[MissionImage], img: MissionImage) -> list[MissionImage]:
    """The images that match ``img`` (the pairs of :func:`_pairs_of` the other way)."""
    n, i = len(images), images.index(img)
    out = []
    for d in range(1, n // 2 + 1):
        j = (i - d) % n
        if 2 * d < n or j < i:
            out.append(images[j])
    return out


def _worse(joint: RegisterResult, own: dict[str, Any]) -> bool:
    """Whether the joint result grades below the image's own (its report ``own``). Within
    one grade the joint one is kept: it agrees with the other images, which a slightly
    smaller CE90 of the image alone does not outweigh."""
    return joint.grade.grade > Grade[own["grade"]]


def _write(
    model: RpcModel, image: Path, fmt: RpcFormat, tags: Mapping[str, str], out: Path
) -> float:
    return write_rpc(model, out, image, fmt, tags)


class MissionTasks:
    """The ``register`` and ``export`` handlers for missions on ``orchestrator``, with the
    files under ``roots`` (this machine's storage roots)."""

    def __init__(
        self, orchestrator: WorkerQueue, roots: StorageRoots, audit: AuditLog | None = None
    ) -> None:
        self.orchestrator, self.roots = orchestrator, roots
        self.audit: AuditLog = audit or NullAuditLog()
        self._missions: OrderedDict[str, Mission] = OrderedDict()
        self._gcps: OrderedDict[str, dict[str, Gcps]] = OrderedDict()
        self._lock = threading.Lock()

    def handlers(self) -> dict[str, Handler]:
        return {kind: _input_errors_final(self._in_job(h, reads=kind != MATCH))
                for kind, h in ((MATCH, self.match), (REGISTER, self.register),
                                (ADJUST, self.adjust), (EXPORT, self.export))}  # fmt: skip

    def _in_job(self, handler: Handler, *, reads: bool = True) -> Handler:
        """``handler``, run in its job's folder as the roots give it (on a machine with no
        shared storage, a copy of the files of the job the task reads, sent back after; a
        tile batch reads none, it only writes its tie points)."""

        @functools.wraps(handler)
        def run(ctx: TaskContext) -> None:
            lease = ctx.lease
            m = self.mission_of(lease)
            with self.roots.task(lease.job_id, f"{m.output}/{lease.job_id}",
                                 _reads(m, lease.image) if reads else ()):  # fmt: skip
                handler(ctx)

        return run

    # ----------------------------------------------------------------------- the mission

    def _per_job[T](self, cache: OrderedDict[str, T], job_id: str, load: Callable[[], T]) -> T:
        """``cache``'s entry for the job, loaded once (the most recent jobs' are kept)."""
        with self._lock:
            if (found := cache.get(job_id)) is not None:
                cache.move_to_end(job_id)
                return found
        found = load()
        with self._lock:
            cache[job_id] = found
            while len(cache) > _CACHED_MISSIONS:
                cache.popitem(last=False)
        return found

    def mission(self, job_id: str) -> Mission:
        def load() -> Mission:
            try:
                return Mission.model_validate_json(self.orchestrator.payload(job_id))
            except ValueError as exc:
                raise PermanentTaskError(f"the job carries no valid mission: {exc}") from exc

        return self._per_job(self._missions, job_id, load)

    def mission_of(self, lease: Lease) -> Mission:
        """The mission as the lease's image is registered with (:meth:`Mission.alone`); read
        again when the image was added to the job, or its ground fetched, since."""
        for _ in range(2):
            m = self.mission(lease.job_id)
            with contextlib.suppress(KeyError):
                found = m.alone(lease.image)
                if not (m.grows and found.to_fetch):
                    return found
            with self._lock:
                self._missions.pop(lease.job_id, None)
        raise PermanentTaskError(f"{lease.image} is not in its job's mission, or lacks its "
                                 "heights or orthophoto")  # fmt: skip

    def gcps(self, m: Mission, job_id: str) -> dict[str, Gcps]:
        """The mission's GCPs, by image (none when it has no GCP file); read once per job,
        so every image and stage of it sees one version of the file (an edit, a point
        switched off say, is refitted by submitting the mission again)."""
        spec = m.gcps
        if spec is None:
            return {}
        names = [i.name for i in m.images]
        return self._per_job(self._gcps, job_id,
                             lambda: read_gcps(self.roots.resolve(spec.path), names))  # fmt: skip

    def _folders(self, m: Mission, job_id: str, image: str) -> tuple[Path, Path]:
        """The image's output folder and work folder."""
        job = self.roots.resolve(f"{m.output}/{job_id}")
        return job / image, job / _WORK / image

    def _ties(self, m: Mission, job_id: str, image: str) -> Path | None:
        """Where an image's tie points are kept: by its tile batches (``match``), or for
        its other areas (aoi-focus matches the whole image for each area, so it matches
        once); else None."""
        focus = m.aoi is not None and RpcScope(m.aoi.scope) is RpcScope.AOI_FOCUS
        if not focus and m.match_batches_of() == 1:
            return None
        return self._folders(m, job_id, image)[1] / "ties"

    def _prepare(
        self, m: Mission, img: MissionImage, given: str | None
    ) -> tuple[RpcModel, Band, HeightService]:
        """The image's RPC, band (``given`` by the user, if asked) and heights; asks which
        bands when they are not known (FR-ASK-001), or the answer cannot be used."""
        resolve = self.roots.resolve
        image = resolve(img.path)
        rpc = resolve(img.rpc) if img.rpc else None
        geoid = resolve(m.geoid) if m.geoid else None
        dem = [resolve(d) for d in m.dem]
        try:
            told = None if given is None else parse_band(given)
        except ValueError:  # an answer the image cannot use: asked again
            with open_image(image) as src:
                raise NeedsAnswerError(bands_question(src.count, given)) from None
        try:
            return prepare(image, dem, geoid, rpc, told)
        except BandError as exc:  # ask, don't guess (FR-ASK-001)
            unusable = None if isinstance(exc, UnknownBandsError) else given
            raise NeedsAnswerError(bands_question(exc.count, unusable)) from None

    # ----------------------------------------------------------------------------- match

    def match(self, ctx: TaskContext) -> None:
        """Match one tile batch of the image against the orthophoto and keep its tie
        points for ``register`` (:func:`georeg.pipeline.match_batch`)."""
        lease = ctx.lease
        m = self.mission_of(lease)
        img = m.image(lease.image)
        ties = self._ties(m, lease.job_id, lease.image)
        if (n := m.match_batches_of()) == 1 or ties is None or m.ortho is None:  # not queued
            raise PermanentTaskError("the mission's images are not matched in tile batches")
        ctx.report(0.0, f"reading the image, its RPC and the heights (tile batch "
                   f"{lease.index + 1} of {n})")  # fmt: skip
        resolve = self.roots.resolve
        try:
            model, band, heights = self._prepare(m, img, ctx.answer(BANDS))
        except NeedsAnswerError:  # register asks, once: then matches every tile itself
            why = "left to the register task, which asks for the bands"
            self.orchestrator.log(
                lease.job_id, f"{lease.image}: tile batch {lease.index + 1} {why}"
            )
            return
        ctx.check()
        ctx.report(0.1, f"orthorectifying and matching tile batch {lease.index + 1} of {n}")
        # A straggler's two copies may both write the batch: the same bytes, written whole
        # (atomic_write), so the later one, even after register has read it, changes nothing.
        match_batch(resolve(img.path), resolve(m.ortho), heights, model, ties, (lease.index, n),
                    params=_params(m, band), device=_device(ctx), route=m.route,
                    matcher=m.matcher)  # fmt: skip

    # -------------------------------------------------------------------------- register

    def register(self, ctx: TaskContext) -> None:
        lease = ctx.lease
        m = self.mission_of(lease)
        unit = m.unit(lease.image)
        img = unit.image
        if m.ortho_export is not None:
            target_crs(m.ortho_export.crs)  # an unknown CRS fails now, not after the work
        aoi = None if unit.area is None else Aoi.from_geojson(unit.area.geometry)
        _, work = self._folders(m, lease.job_id, lease.image)
        resolve = self.roots.resolve
        image = resolve(img.path)
        ctx.report(0.0, "reading the image, its RPC and the heights")
        given = ctx.answer(BANDS)
        model, band, heights = self._prepare(m, img, given)
        ctx.check()
        target = m.target_ce90_m
        params = _params(m, band)
        dev = _device(ctx)
        job = None  # the route the tie points with other images are matched on
        if m.ortho is None:  # graded in the adjustment, by its agreement with the others
            job = choose_route(dev, m.route, m.matcher)
            le90 = scene_dem_le90_m(heights.grid.steep_share(params.steep_grade), params)
            result = relative(image, model, None, dem_le90_m=le90,
                              vendor_ce90_m=m.vendor_ce90(img), eros_c=img.eros_c,
                              params=params, route=job.route.value,
                              matcher=job.matcher)  # fmt: skip
        else:
            ctx.report(0.1, "orthorectifying, matching, fitting and verifying")
            gcps = self.gcps(m, lease.job_id).get(img.name)
            # GCPs alone where the image has control points; elsewhere automatic matching.
            only = m.gcps is not None and m.gcps.mode == "only"
            control = gcps is not None and gcps.has_control
            if only and not control:
                self.orchestrator.log(lease.job_id, f"{lease.image}: no GCP control points; "
                                      "matched automatically")  # fmt: skip
            result = register(image, resolve(m.ortho), heights, model,
                              vendor_ce90_m=m.vendor_ce90(img), eros_c=img.eros_c,
                              params=params, route=m.route, matcher=m.matcher, device=dev,
                              gcps=gcps, gcp_only=only and control, aoi=aoi,
                              ties=self._ties(m, lease.job_id, img.name))  # fmt: skip
        ctx.check()
        if given:  # the report says what the user chose (FR-ASK-005)
            note = f"bands {given}, as answered by the user"
            result = dataclasses.replace(result, warnings=(*result.warnings, note))
        clear_member(work)  # an earlier try's part of the block
        if m.joint:
            self._keep_for_block(ctx, m, img, work, model, heights, result, job)
        # Last: an image is in the block only once its own report is kept.
        self._keep(lease, lease.image, work, image, model, result, target)
        self.provisional(ctx, m)

    def _keep(  # noqa: PLR0917 (the run and where it goes)
        self,
        lease: Lease,
        name: str,
        work: Path,
        image: Path,
        model: RpcModel,
        result: RegisterResult,
        target: float,
        adjustment: dict[str, Any] | None = None,
    ) -> None:
        """Keep the image's report and, graded A to C, its corrected RPC for ``export``."""
        job_id = lease.job_id
        out = report(image, result, target)
        out["adjustment"] = adjustment or {"mode": "image"}
        work.mkdir(parents=True, exist_ok=True)
        corrected = work / "corrected_rpc.txt"
        corrected.unlink(missing_ok=True)  # an earlier try's, or the image's own fit's
        # rpc_error: why a grade A to C gets no corrected RPC (D and F never get one).
        folded, out["rpc_error"], out["rpc_fold_error_px"] = writable_rpc(model, result)
        if folded is not None:
            atomic_write(corrected, lambda p: p.write_text(rpc_to_text(folded.model)))
        text = json.dumps(out)
        if adjustment is None:  # the image's own fit, which the joint one is compared with
            atomic_write(work / OWN_REPORT, lambda p: p.write_text(text))
        atomic_write(work / "report.json", lambda p: p.write_text(text))
        ce90 = "no CE90" if out["ce90_m"] is None else f"CE90 {out['ce90_m']:.2f} m"
        how = f"{result.route} route, {result.fitted_by}"
        joint = " (joint)" if adjustment else ""
        self.orchestrator.log(job_id, f"{name}: graded {out['grade']}{joint}, {ce90} ({how})")
        self.audit.record(worker_actor(lease.worker), "image.graded",
                          subject={"job_id": job_id, "image": name},
                          detail={"grade": out["grade"], "ce90_m": out["ce90_m"],
                                  "joint": bool(adjustment), "route": result.route,
                                  "matcher": result.fitted_by})  # fmt: skip

    def _keep_for_block(  # noqa: PLR0917 (the image's run)
        self,
        ctx: TaskContext,
        m: Mission,
        img: MissionImage,
        work: Path,
        model: RpcModel,
        heights: HeightService,
        result: RegisterResult,
        route: JobRoute | None = None,
    ) -> None:
        """Keep the image's part of the joint adjustment: its control (none when the mission
        has no orthophoto), and its tie points with each image it matches with
        (:func:`_pairs_of`) that overlaps it, on ``route`` (by default the result's)."""
        no_ortho = m.ortho is None
        if not no_ortho and (result.train is None or not result.train.count):
            return  # nothing to anchor it: it stays out of the block
        control = result.train if result.train is not None else TiePoints.empty()
        keep_member(work, model, control, held=result.held_out,
                    shift_only=result.shift_only, vendor_ce90_m=m.vendor_ce90(img),
                    gsd_m=result.gsd_m, dem_le90_m=result.dem_le90_m or 1.0,
                    relative=no_ortho)  # fmt: skip
        resolve = self.roots.resolve
        job_id = ctx.lease.job_id
        # Its own pairs, and, if it asked for its bands, those left to it meanwhile.
        partners = _pairs_of(m.images, img)
        if ctx.answer(BANDS) is not None:
            partners += [p for p in _matched_by(m.images, img)
                         if left_to(self._folders(m, job_id, p.name)[1], img.name)]  # fmt: skip
        if route is None:
            route = choose_route(_device(ctx), result.route, result.matcher)
        with open_image(resolve(img.path)) as src:
            me = PairImage(src, model, result.band)
            for n, other in enumerate(partners):
                ctx.check()
                ctx.report(0.8 + 0.2 * n / len(partners), f"matching with {other.name}")
                path = resolve(other.path)
                try:
                    their = read_rpc_text(resolve(other.rpc)) if other.rpc else read_rpc(path)
                    with open_image(path) as osrc:
                        band = self._band_of(job_id, other.name, osrc)
                        them = PairImage(osrc, their, band)
                        grid = pair_grid(me, them, heights)
                        if grid is None:
                            continue
                        keep_pair(work, other.name, match_pair(me, them, heights, grid, route))
                except BandError:  # it asks the user (again, for an answer it cannot use),
                    # then matches the pair itself
                    leave_pair(work, other.name)
                    self.orchestrator.log(job_id, f"{img.name}: the tie points with "
                                          f"{other.name} wait for its band answer")  # fmt: skip
                except (OSError, ValueError, RpcFormatError) as exc:  # its own task says why
                    why = f"{type(exc).__name__}: {exc}"
                    self.orchestrator.log(ctx.lease.job_id, f"{img.name}: no tie points with "
                                          f"{other.name} ({why})")  # fmt: skip

    def _band_of(self, job_id: str, image: str, src: DatasetReader) -> Band:
        """The band to match of the job's ``image``: from its file and metadata, or else
        from the user's answer, if it was asked (raises BandError if not yet, or if the
        answer cannot be used: the image asks again)."""
        meta = read_metadata(src)
        try:
            return image_band(src.count, meta)
        except UnknownBandsError:
            told = self.orchestrator.answers(job_id, image).get(BANDS)
            if told is None:
                raise
            try:
                override = parse_band(told)
            except ValueError:
                raise UnknownBandsError(src.count) from None
            return image_band(src.count, meta, override)

    # ---------------------------------------------------------------------------- adjust

    def adjust(self, ctx: TaskContext) -> None:
        """The joint adjustment, once every image has registered or failed; the image's
        correction from it, checked and graded as its own fit was. The joint one is kept
        unless it grades worse."""
        lease = ctx.lease
        m = self.mission_of(lease)
        img = m.image(lease.image)
        _, work = self._folders(m, lease.job_id, lease.image)
        log = functools.partial(self.orchestrator.log, lease.job_id)
        # With no orthophoto the image has no fit of its own: it stays graded F.
        stands = "its own fit stands" if m.ortho else "it is not registered"
        me = member(img.name, work)
        if me is None:
            return  # no fit of its own good enough to join the block: its report stands
        ctx.report(0.0, "solving the block")
        params = _params(m)
        work_of = {i.name: self._folders(m, lease.job_id, i.name)[1] for i in m.images}
        try:
            joint = solve_once(work_of, work.parent / _BLOCK, huber_px=params.huber_px)
        except ValueError as exc:
            log(f"{img.name}: the joint adjustment failed ({exc}); {stands}")
            return
        if joint is None or img.name not in joint.names:
            log(f"{img.name}: tied to no other image of the block; {stands}")
            return
        ctx.check()
        own = json.loads((work / OWN_REPORT).read_text())
        resolve = self.roots.resolve
        image = resolve(img.path)
        try:
            if m.ortho is None:  # graded by its ties: no heights, no image matching
                ties = joint.tie_fit(img.name)
                if not np.any(ties[0].weights > 0):  # in the block, but its ties fell away
                    log(f"{img.name}: tied to no other image of the block; {stands}")
                    return
                ctx.report(0.4, "grading the joint correction by the tie points")
                result = relative(image, me.model, ties, dem_le90_m=own["dem_le90_m"],
                                  vendor_ce90_m=m.vendor_ce90(img), eros_c=img.eros_c,
                                  params=params, route=own["route"],
                                  matcher=own["route_matcher"])  # fmt: skip
            else:
                ctx.report(0.2, "reading the heights")
                heights = footprint_heights(image, me.model, [resolve(d) for d in m.dem],
                                            resolve(m.geoid) if m.geoid else None)  # fmt: skip
                ctx.check()
                ctx.report(0.4, "checking the joint correction on the check blocks")
                result = regrade(image, resolve(m.ortho), heights, me.model,
                                 joint.image_fit(img.name), me.control,
                                 vendor_ce90_m=m.vendor_ce90(img), held=me.held,
                                 shift_only=me.shift_only, eros_c=img.eros_c,
                                 params=params, device=_device(ctx),
                                 route=own["route"], matcher=own["route_matcher"],
                                 gcps=self.gcps(m, lease.job_id).get(img.name))  # fmt: skip
        except ValueError as exc:
            log(f"{img.name}: the joint correction could not be checked ({exc}); {stands}")
            return
        ctx.check()
        if _worse(result, own):
            log(f"{img.name}: the joint correction graded {result.grade.grade.name}, its own "
                f"fit {own['grade']}; its own fit stands")  # fmt: skip
            return
        # How the image's own result came to be (a fallback matcher, say) still holds.
        # (Not "no redundancy": the joint fit has the other images' tie points too.)
        notes = tuple(w for w in own["warnings"]
                      if w not in result.warnings and not w.startswith(NO_REDUNDANCY))  # fmt: skip
        result = dataclasses.replace(result, warnings=(*result.warnings, *notes))
        f = joint.fit
        # With no orthophoto the CE90 is the images' agreement; the vendor's is their accuracy.
        adjustment = {"mode": "joint", "relative": m.ortho is None, "images": len(joint.names),
                      "vendor_ce90_m": m.vendor_ce90(img),
                      "tie_points": joint.tie_points, "converged": f.converged,
                      "iterations": f.iterations,
                      "own_fit": {"grade": own["grade"], "ce90_m": own["ce90_m"]}}  # fmt: skip
        self._keep(lease, img.name, work, image, me.model, result, m.target_ce90_m,
                   adjustment)  # fmt: skip

    # ---------------------------------------------------------------------------- export

    def provisional(self, ctx: TaskContext, m: Mission) -> None:
        """A joint mission's image, exported from its own fit as soon as that is graded,
        at the end of its register task, to ``<image>/provisional/``: the corrected RPC
        files (graded A to C) and the QA JSON. Not for an area's clip (its RPC is the
        clip's), nor once the final export is out (a late task). Best effort: a failure is
        logged, and the final export still comes."""
        if not m.joint or (m.aoi is not None and m.aoi.scope == "aoi"):
            return
        lease = ctx.lease
        folder, work = self._folders(m, lease.job_id, lease.image)
        if (folder / f"{lease.image}_qa.json").exists():
            return
        try:
            out: dict[str, Any] = json.loads((work / "report.json").read_text())
            early = folder / PROVISIONAL
            early.mkdir(parents=True, exist_ok=True)
            out["provisional"] = True
            out["rpc_out"] = out["ortho_out"] = None
            corrected = work / "corrected_rpc.txt"
            if corrected.exists():
                model = read_rpc_text(corrected)
                ctx.check()
                out["rpc_out"] = self._write_rpcs(ctx, m.unit(lease.image).image, lease.image,
                                                  model, early, copy_image=False)  # fmt: skip
            out["job"] = self._provenance(lease, m, out)
            qa = early / f"{lease.image}_qa.json"
            atomic_write(qa, lambda p: p.write_text(json.dumps(out, indent=2) + "\n"))
        except (OSError, ValueError, PermanentTaskError) as exc:
            self.orchestrator.log(lease.job_id, f"{lease.image}: no provisional export ({exc})")
            return
        self.audit.record(worker_actor(lease.worker), "image.exported",
                          subject={"job_id": lease.job_id, "image": lease.image},
                          detail={"grade": out.get("grade"), "rpc": out["rpc_out"] is not None,
                                  "ortho": False, "provisional": True})  # fmt: skip

    def _provenance(self, lease: Lease, m: Mission, out: dict[str, Any]) -> dict[str, Any]:
        """The QA JSON's ``job`` entry: where the export came from, and the image's
        licence tag."""
        unit = m.unit(lease.image)
        return {
            "job_id": lease.job_id,
            "owner": m.owner,
            "image": unit.image.path,
            "area": None if unit.area is None else unit.area.name,
            "ortho": m.ortho,
            "dem": list(m.dem),
            "geoid": m.geoid,
            "engine": f"georeg {georeg.__version__}",
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "licence": _licence(m, lease.image, out),
            "marking": m.marking,
        }

    def export(self, ctx: TaskContext) -> None:
        lease = ctx.lease
        m = self.mission_of(lease)
        unit = m.unit(lease.image)
        img = unit.image
        folder, work = self._folders(m, lease.job_id, lease.image)
        qa = folder / f"{lease.image}_qa.json"
        try:
            out: dict[str, Any] = json.loads((work / "report.json").read_text())
        except FileNotFoundError as exc:
            if qa.exists():  # an earlier try exported and cleaned up, then lost its lease
                return
            raise PermanentTaskError("the register stage left no report") from exc
        folder.mkdir(parents=True, exist_ok=True)
        corrected = work / "corrected_rpc.txt"
        ctx.report(0.0, "writing the corrected RPC and the QA report")
        out["rpc_out"] = out["ortho_out"] = None
        tags = _output_tags(m, lease.image, out)
        if corrected.exists():  # graded A to C (D and F are not exported: FR-OUT-010)
            model = read_rpc_text(corrected)
            source = self.roots.resolve(img.path)
            crop = (out.get("aoi") or {}).get("crop")
            if crop is None:
                # An area of the whole image (aoi-focus): the RPC files only, not a copy of
                # the whole image for every area.
                out["rpc_out"] = self._write_rpcs(ctx, img, lease.image, model, folder,
                                                  copy_image=m.aoi is None,
                                                  tags=tags)  # fmt: skip
            else:  # scope aoi: the RPC is the area's clip's (pixel (0, 0) at its corner)
                out["rpc_out"] = self._write_clip(ctx, source, lease.image, model, folder,
                                                  crop, tags)  # fmt: skip
                source = self.roots.resolve(out["rpc_out"]["clip"]["path"])
            if (spec := m.ortho_export) is not None:
                out["ortho_out"] = self._write_ortho(ctx, m, source, lease.image, spec=spec,
                                                     model=model, folder=folder,
                                                     work=work, tags=tags)  # fmt: skip
        out["job"] = self._provenance(lease, m, out)
        # The audit log's head, kept outside it: a log later cut short or written again
        # no longer holds it (Lior, 13 Dec).
        if (head := self.audit.anchor(f"job {lease.job_id} {lease.image}")) is not None:
            out["audit"] = {"head": head}
        ctx.check()
        atomic_write(qa, lambda p: p.write_text(json.dumps(out, indent=2) + "\n"))
        self.roots.send(qa)  # before the last-area check: of two at once, one sees both
        made_pdf = self._write_report(ctx, qa, img, unit.area)
        self.audit.record(worker_actor(lease.worker), "image.exported",
                          subject={"job_id": lease.job_id, "image": lease.image},
                          detail={"grade": out.get("grade"), "rpc": out["rpc_out"] is not None,
                                  "ortho": out["ortho_out"] is not None,
                                  "report": made_pdf})  # fmt: skip
        shutil.rmtree(folder / PROVISIONAL, ignore_errors=True)  # superseded
        shutil.rmtree(work, ignore_errors=True)
        ties = self._ties(m, lease.job_id, img.name)
        job = f"{m.output}/{lease.job_id}"
        if ties is not None and all(  # the image's last area is out
            self.roots.exists(f"{job}/{u.name}/{u.name}_qa.json")
            for u in m.units() if u.image.name == img.name
        ):  # fmt: skip
            shutil.rmtree(ties.parent, ignore_errors=True)
        with contextlib.suppress(OSError):  # other images' work is still there
            work.parent.rmdir()

    def _write_report(
        self, ctx: TaskContext, qa: Path, img: MissionImage, area: MissionArea | None
    ) -> bool:
        """The image's PDF report beside its QA JSON (FR-OUT-007), with the job's log so
        far. A report that cannot be made never fails the export: the coordinator makes it
        again when it is asked for, and the reason is logged here."""
        ctx.report(0.95, "writing the PDF report")
        try:
            events = self.orchestrator.status(ctx.lease.job_id).events
            pdf.write_report(qa, self.roots.resolve, supplier_rpc=img.rpc,
                             area=None if area is None else area.geometry,
                             events=events)  # fmt: skip
        except Exception as exc:
            _log.warning("%s: no PDF report (%s: %s)", ctx.lease.image, type(exc).__name__,
                         exc)  # fmt: skip
            return False
        return True

    def _write_rpcs(
        self,
        ctx: TaskContext,
        img: MissionImage,
        name: str,
        model: RpcModel,
        folder: Path,
        *,
        copy_image: bool = True,
        tags: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Write the corrected RPC in the supplier's format and as ``<name>.RPB`` (and, if
        ``copy_image``, an image copy carrying it, when it came inside the image); the QA
        JSON's ``rpc_out`` entry, with each file's stored path."""
        image = self.roots.resolve(img.path)
        sidecar = self.roots.resolve(img.rpc) if img.rpc else None
        native = native_rpc(image, sidecar)
        rpb = f"{name}.RPB"
        targets = [] if native is None else [("native", *native)]
        if native is None or native[0].casefold() != rpb.casefold():
            targets.append(("rpb", rpb, RpcFormat.RPB))
        written: dict[str, Any] = {"native": None}  # None: embedded, the .RPB carries it
        for role, file, fmt in targets:
            out = folder / file
            try:
                written[role] = self._written(out, model, image, fmt)
            except RpcFormatError as exc:
                raise PermanentTaskError(str(exc)) from exc
        written.setdefault("rpb", written["native"])  # the supplier's file is an .RPB
        # An RPC inside a GeoTIFF or NITF: also a copy of the image carrying the corrected
        # one (Lior, 12 Dec), as the supplier delivered it; the RPC files stand without it.
        written["image"] = None
        if copy_image and native is None and (fmt := format_for(image)) in IMAGE_COPY:
            ctx.check()
            ctx.report(0.05, "copying the image with the corrected RPC inside")
            try:
                check_image_copy(fmt, image)  # the headers, before a large copy
                out = folder / f"{name}{image.suffix}"
                written["image"] = self._written(out, model, image, fmt, tags)
            except RpcFormatError as exc:
                written["image"] = {"error": str(exc)}
        return written

    def _write_clip(  # noqa: PLR0917 (the clip and where it goes)
        self,
        ctx: TaskContext,
        image: Path,
        name: str,
        model: RpcModel,
        folder: Path,
        crop: dict[str, int],
        tags: Mapping[str, str],
    ) -> dict[str, Any]:
        """Write ``<name>.tif``, the area's clip of ``image`` carrying its corrected RPC
        ``model``, and ``<name>.RPB`` beside it; the QA JSON's ``rpc_out`` entry."""
        ctx.report(0.05, "clipping the image to the area")
        clip = folder / f"{name}.tif"
        window = (crop["row0"], crop["col0"], crop["rows"], crop["cols"])
        atomic_write(clip, lambda p: write_crop(image, p, window, model, tags=tags))
        rpb = self._written(folder / f"{name}.RPB", model, clip, RpcFormat.RPB)
        return {
            "clip": {"path": self.roots.store(clip), "crop": crop},
            "rpb": rpb,
            "native": None,
            "image": None,
        }

    def _written(self, out: Path, model: RpcModel, image: Path, fmt: RpcFormat,
                 tags: Mapping[str, str] | None = None) -> dict[str, Any]:  # fmt: skip
        """Write ``model`` to ``out`` as ``fmt`` (``tags`` in a GeoTIFF copy); its entry
        in the QA JSON."""
        error = atomic_write(out, functools.partial(_write, model, image, fmt, tags or {}))
        return {"path": self.roots.store(out), "format": str(fmt), "format_error_px": error}

    def _write_ortho(
        self,
        ctx: TaskContext,
        m: Mission,
        image: Path,
        name: str,
        *,
        spec: OrthoExport,
        model: RpcModel,
        folder: Path,
        work: Path,
        tags: Mapping[str, str],
    ) -> dict[str, Any]:
        """Write ``<name>_ortho.tif``, ``image`` orthorectified with its corrected RPC
        ``model``; the QA JSON's ``ortho_out`` entry."""
        resolve = self.roots.resolve
        ctx.report(0.1, "reading the heights for the orthophoto")
        heights = footprint_heights(image, model, [resolve(d) for d in m.dem],
                                    resolve(m.geoid) if m.geoid else None)  # fmt: skip
        out = folder / f"{name}_ortho.tif"
        nodata = spec.nodata if spec.outside == "nodata" else None  # else masked
        layout = spec.format or OrthoDefaults().format  # set when submitted, by the settings

        def progress(done: float) -> None:
            ctx.check()
            ctx.report(0.1 + 0.85 * done, "orthorectifying every band")

        def write(path: Path) -> OrthoOutput:
            return write_ortho(image, model, heights, path, crs=spec.crs, pixel_m=spec.pixel_m,
                               work=work, nodata=nodata, layout=layout,
                               progress=progress, tags=tags)  # fmt: skip

        try:
            made = atomic_write(out, write)
        except ValueError as exc:  # a grid too large, edges off the DEM: the RPC files stand
            return {"error": str(exc)}
        g = made.grid
        return {"path": self.roots.store(out), "crs": spec.crs, "pixel_m": made.pixel_m,
                "resolution": [g.transform.a, -g.transform.e], "size": [g.width, g.height],
                "coverage": made.coverage, "resampling": "cubic",
                "outside": "mask" if nodata is None else "nodata", "nodata": nodata,
                "format": layout}  # fmt: skip


def _licence(m: Mission, image: str, out: dict[str, Any]) -> dict[str, str | None] | None:
    """``image``'s licence tag: the mission's, with what the register stage read from the
    supplier's files where the mission gave none (FR-SRC-004)."""
    return licence_tag(m.unit(image).image.licence, out.get("sensor") or {})


def _output_tags(m: Mission, image: str, out: dict[str, Any]) -> dict[str, str]:
    """The metadata tags of ``image``'s GeoTIFF outputs: its licence tag and the
    deployment's marking."""
    tags = {f"GEOREG_LICENCE_{k.upper()}": v
            for k, v in (_licence(m, image, out) or {}).items() if v}  # fmt: skip
    if m.marking:
        tags["GEOREG_MARKING"] = m.marking
    return tags
