"""A registration mission: what a user submits, and the job the queue runs for it.

A mission names its images, the orthophoto, the DEM tiles (and geoid), the accuracy target
and the output folder, every file as a stored path under a named storage root
(:mod:`georeg.jobs.storage`). :meth:`Mission.job_spec` turns it into the queue's job: each
image runs two or three stages,

1. ``register`` (one task): orthorectify, match, fit the RPC bias, verify and grade
   (:func:`georeg.pipeline.register`): on a GPU worker when one is on line and on a CPU
   worker otherwise; only on a GPU or only on a CPU when the mission names that route;
   in a joint mission, also match the image with about half the others that overlap it
   (each pair once), and export it provisionally from its own fit (its RPC files and QA
   JSON, in ``<image>/provisional/``), so a user has it before the whole block is solved
   (Lior, 13 Dec); the final export removes it;
2. ``adjust``, joint missions only (one task, CPU), once every image has registered or
   failed: the joint adjustment of the images (:mod:`georeg.jobs.joint`), whose
   correction of the image is then checked and graded as its own fit was;
3. ``export`` (one task, CPU; in a joint mission once every image has adjusted, as it
   clears the work folder the adjustment reads): write the corrected RPC and the QA JSON to
   the output folder (:mod:`georeg.jobs.registration`); when the RPC came inside the
   image, also a copy of the image carrying the corrected one; and when the mission asks
   for it, an orthorectified copy of the image (:mod:`georeg.geometry.ortho_export`).

A mission whose orthophoto or heights are still to be downloaded (a saved map service, the
online heights) is queued at once, and first runs a ``fetch`` stage, on the coordinator
(:mod:`georeg.coordinator.fetching`): it downloads them once for the whole job and puts
their paths in the job's mission, which the stages after it read.

With the coordinator's ``--match-batches`` above 1, an image registered against an
orthophoto, with no AOI and no GCPs-alone fit, first runs a ``match`` stage: its tiles,
split into that many batches, each a task any worker may run, matched and kept in the
work folder; ``register`` then joins their tie points and fits once (Phase 5: the same
result as one task over every tile).

The mission travels with the job as its payload, in JSON, so every worker reads the same
mission from the queue.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Annotated, Any, Final, Literal, NamedTuple, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from georeg.jobs.model import (
    MAX_IMAGES,
    MAX_PAYLOAD_BYTES,
    MAX_TASKS,
    ImageSpec,
    JobFullError,
    JobSpec,
    Resource,
    StageSpec,
)
from georeg.jobs.storage import normalize
from georeg.qa.targets import TARGET_RANGE_M
from georeg.settings import NoData, OrthoFormat, Outside, Settings

#: An owner's name, shown in logs and screens: no control characters.
NAME_PATTERN: Final = r"^[\w][\w .:@+-]{0,199}$"
#: An image's name, also its output folder's: no characters Windows refuses in a file name
#: (``:`` among them), and no space or dot at the end, which Windows drops.
IMAGE_NAME_PATTERN: Final = r"^[\w](?:[\w .@+-]{0,198}[\w@+-])?$"
_WINDOWS_RESERVED: Final = re.compile(r"(?i)con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]")
#: The DEM tiles one mission may name.
MAX_DEM_TILES: Final = 10_000

#: Room kept in a growing job's payload for the paths each image's fetch will add to it.
GROUND_BYTES: Final = 2048

#: The most images added to one job (areas counted): each one that joins reads the whole
#: mission again, in the queue's own step.
MAX_GROWN: Final = 1000

FETCH: Final = "fetch"
MATCH: Final = "match"
REGISTER: Final = "register"
#: The most tile batches one image's matching is split into.
MAX_MATCH_BATCHES: Final = 256
ADJUST: Final = "adjust"
EXPORT: Final = "export"


#: A file as ``root:relative/path`` (see :mod:`georeg.jobs.storage`), kept in its one
#: stored form.
StoredPath = Annotated[str, AfterValidator(normalize)]
Name = Annotated[str, Field(pattern=NAME_PATTERN)]


def _not_reserved(name: str) -> str:
    if _WINDOWS_RESERVED.fullmatch(name.split(".", maxsplit=1)[0].rstrip()):
        raise ValueError(f"{name}: a name Windows reserves for a device; give another name")
    return name


def image_name(stem: str) -> str:
    """``stem`` as a mission takes it: what Windows or a mission refuses becomes ``_``."""
    name = re.sub(r"[^\w .@+-]", "_", stem)[:180].rstrip(" .")
    device = _WINDOWS_RESERVED.fullmatch(name.split(".", maxsplit=1)[0].rstrip())
    return name if re.match(r"\w", name) and not device else f"_{name}"


PositiveM = Annotated[float, Field(gt=0, allow_inf_nan=False)]


#: Where a mission's registration runs, by its route; auto (or none) prefers a GPU.
_WHERE: dict[str | None, Resource] = {"cpu": Resource.CPU, "gpu": Resource.GPU}


class MissionModel(BaseModel):
    """A request's shape: no unknown fields, and values that do not change."""

    model_config = ConfigDict(extra="forbid", frozen=True)


#: A licence field: one line of printable text.
LicenceText = Annotated[str, Field(min_length=1, max_length=200, pattern=r"^[^\x00-\x1f\x7f]+$")]

_LICENCE_TEXT: TypeAdapter[str] = TypeAdapter(LicenceText)


class Licence(MissionModel):
    """An image's licence tag (FR-SRC-004): recorded and shown in every output and
    report, never enforced. A field left out is taken from the supplier's metadata where
    it has one (the order ID of a Maxar ``.IMD``)."""

    provider: LicenceText | None = None
    licence: LicenceText | None = None
    order_id: LicenceText | None = None


def licence_tag(given: Licence | None, supplier: Mapping[str, Any]) -> dict[str, str | None] | None:
    """An image's licence tag as outputs carry it: each field as given, else as the
    supplier's files state it (``supplier``: the sensor metadata, with ``provider``,
    ``licence`` and ``order_id``); None when nothing is known."""
    tag = (given or Licence()).model_dump()
    tag = {k: v or _licence_text(supplier.get(k)) for k, v in tag.items()}
    return tag if any(tag.values()) else None


def _licence_text(value: object) -> str | None:
    """``value`` when it is a licence field as :class:`Licence` takes one (one line, at
    most 200 characters), else None: a supplier's file is not trusted to be."""
    try:
        return _LICENCE_TEXT.validate_python(value) if isinstance(value, str) else None
    except ValidationError:
        return None


class Ground(MissionModel):
    """The heights and the orthophoto one image is registered to, where its mission names
    none: empty until they are found or downloaded."""

    dem: Annotated[tuple[StoredPath, ...], Field(max_length=MAX_DEM_TILES)] = ()
    geoid: StoredPath | None = None
    ortho: StoredPath | None = None


class MissionImage(MissionModel):
    """One image of the mission."""

    path: StoredPath
    #: Unique within the mission, ignoring case; the image's file name without its suffix
    #: if not given. Its outputs go in a folder of this name.
    name: Annotated[str, Field(pattern=IMAGE_NAME_PATTERN), AfterValidator(_not_reserved)]
    #: An ``_RPC.TXT``-style sidecar to read the RPC from, if not the image's own.
    rpc: StoredPath | None = None
    #: The supplier's stated CE90 for this image, if not the mission's.
    vendor_ce90_m: PositiveM | None = None
    #: An EROS C image (graded F: not registered).
    eros_c: bool = False
    #: Its licence tag, if any.
    licence: Licence | None = None
    #: Its own ground, in a mission that takes more images as they come
    #: (:meth:`Mission.growing`): set by the coordinator, whatever the request says.
    ground: Ground | None = None

    @model_validator(mode="before")
    @classmethod
    def _default_name(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and data.get("name") is None
            and isinstance(data.get("path"), str)
        ):
            stem = PurePosixPath(data["path"].partition(":")[2].replace("\\", "/")).stem
            data = {**data, "name": stem}
        return data


class OrthoExport(MissionModel):
    """An orthorectified copy of each image graded A to C, made with its corrected RPC and
    the DEM: every band, as a Cloud-Optimized GeoTIFF unless another layout is asked for."""

    #: The CRS, chosen by the user (SRS FR-CRS-003: EPSG:4326, a WGS 84 / UTM zone,
    #: EPSG:3857 or any EPSG code); never picked for them. Checked by the worker, which has
    #: PROJ.
    crs: Annotated[str, Field(pattern=r"^EPSG:[0-9]{4,6}$")]
    #: The pixel size on the ground, in metres; None keeps the image's own (Lior, 12 Dec).
    pixel_m: Annotated[float, Field(gt=0, le=1000, allow_inf_nan=False)] | None = None
    #: Pixels the image does not cover: masked, or given the no-data value ``nodata``.
    #: None takes the system's setting (:mod:`georeg.settings`) when the mission is submitted.
    outside: Outside | None = None
    nodata: NoData | None = None
    #: The file layout; None takes the system's setting (COG unless changed).
    format: OrthoFormat | None = None


class GcpInput(MissionModel):
    """The operator's ground control points (:mod:`georeg.gcp`): a CSV file."""

    path: StoredPath
    #: "with_auto": the control points join the automatic tie points (the default);
    #: "only": the fit has the control points alone, in the images that have some (the
    #: others are matched automatically).
    mode: Literal["with_auto", "only"] = "with_auto"


#: Areas one mission may name.
MAX_AREAS: Final = 50
#: The longest GeoJSON one area may carry, in bytes (a detailed border is under 1 MB).
MAX_AREA_BYTES: Final = 1_000_000
#: The most all of a mission's areas may hold together (a job's payload is at most 8 MiB).
MAX_AREAS_BYTES: Final = 4_000_000


def _unique_ignoring_case(names: list[str], what: str) -> None:
    """Refuse repeated ``names`` (output folders are named after them, and Windows and macOS
    ignore case)."""
    counts = Counter(n.casefold() for n in names)
    if repeated := [n for n in names if counts[n.casefold()] > 1]:
        raise ValueError(f"{what} names must be unique, ignoring case; repeated: "
                         + ", ".join(repeated[:5]))  # fmt: skip


class MissionArea(MissionModel):
    """One area of interest: its own corrected RPC, report and image clip per image."""

    #: Unique within the mission, ignoring case; joins the image's name in the output
    #: folder's (``<image>@<area>``).
    name: Annotated[str, Field(pattern=r"^[\w](?:[\w.+-]{0,62}[\w+-])?$")]
    #: GeoJSON in WGS 84 (lon, lat): a Polygon or MultiPolygon, or a Feature or
    #: FeatureCollection holding them.
    geometry: dict[str, Any]
    #: The geometry's size as compact JSON, in bytes.
    _bytes: int = PrivateAttr(default=0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        self._bytes = len(json.dumps(self.geometry, separators=(",", ":")))
        if self._bytes > MAX_AREA_BYTES:
            raise ValueError(f"an area's geometry is over {MAX_AREA_BYTES} bytes")
        from georeg.aoi import Aoi  # noqa: PLC0415 (the engine's: loaded when an AOI is given)

        Aoi.from_geojson(self.geometry)  # polygons of finite (lon, lat) pairs, or ValueError
        return self


class MissionAoi(MissionModel):
    """AOI mode (SRS FR-AOI-001, FR-AOI-010): each area is registered and exported
    separately for every image, each image on its own (Lior, 13 Dec)."""

    areas: Annotated[tuple[MissionArea, ...], Field(min_length=1, max_length=MAX_AREAS)]
    #: ``aoi``: an RPC valid in the area only, for the image clipped to the area (the
    #: default); ``aoi-focus``: an RPC for the whole image that favours the area.
    scope: Literal["aoi", "aoi-focus"] = "aoi"


class Unit(NamedTuple):
    """What one queue entry of the mission registers: an image, or one area of it."""

    name: str
    image: MissionImage
    area: MissionArea | None


class Mission(MissionModel):
    owner: Name
    images: Annotated[tuple[MissionImage, ...], Field(min_length=1, max_length=MAX_IMAGES)]
    #: The orthophoto the images are registered to; required, so that leaving it out is
    #: never an accident. None (given as null): the images are adjusted to each
    #: other alone, with the vendor's accuracy as the block's anchor; each is graded C at
    #: best and marked as not checked against an orthophoto (Lior, 12 Dec).
    ortho: StoredPath | None
    #: A saved map-service connection to fetch the orthophoto from, instead of naming a
    #: file: the coordinator fetches the images' area as the job's first stage and sets
    #: ``ortho`` to it (Lior, 14 Dec).
    ortho_connection: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] | None = None
    #: The DEM tiles. Left out (empty), the coordinator takes them, and their geoid, from
    #: the height share over the images (serve --height), or downloads them as the job's
    #: first stage; no worker runs a mission without.
    dem: Annotated[tuple[StoredPath, ...], Field(max_length=MAX_DEM_TILES)] = ()
    #: The geoid grid, when the DEM's heights are above the geoid.
    geoid: StoredPath | None = None
    #: The output folder; each job writes under ``<output>/<job id>/<image>/``.
    output: StoredPath
    #: The accuracy gate: CE90 against the orthophoto, in metres (3, 5 or 10 m).
    target_ce90_m: Annotated[float, Field(ge=TARGET_RANGE_M[0], le=TARGET_RANGE_M[1])] = 3.0
    #: The supplier's stated CE90 for images that do not give their own.
    vendor_ce90_m: PositiveM | None = None
    #: Matching route and matcher (see :mod:`georeg.matching.route`); None chooses. The
    #: matcher's name is checked by the worker: the coordinator does not load the matchers.
    route: Literal["auto", "cpu", "gpu"] | None = None
    matcher: Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")] | None = None
    #: An orthorectified copy of each image, if asked for.
    ortho_export: OrthoExport | None = None
    #: How the images' corrections are found: each on its own against the orthophoto
    #: ("image"), or all together ("joint"), adding the tie points between overlapping
    #: images. None: joint when the mission has several images (SRS FR-ENG-003).
    adjustment: Literal["image", "joint"] | None = None
    #: Ground control points measured by hand, if any.
    gcps: GcpInput | None = None
    #: Areas of interest, if not the whole images.
    aoi: MissionAoi | None = None
    #: The classification marking of every output (restricted mode, NFR-SEC-005): set by
    #: the coordinator from its deployment, whatever the request says.
    marking: LicenceText | None = None
    #: Tile batches each image's matching is split into: set by the coordinator from its
    #: deployment (serve --match-batches), whatever the request says. See
    #: :meth:`match_batches_of`.
    match_batches: Annotated[int, Field(ge=1, le=MAX_MATCH_BATCHES)] = 1

    _by_name: dict[str, Unit] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Self:
        _unique_ignoring_case([i.name for i in self.images], "image")
        if self.vendor_ce90_m is None and any(i.vendor_ce90_m is None for i in self.images):
            raise ValueError("give vendor_ce90_m for the mission or for every image")
        units = self._units()
        if self.aoi is not None:  # first: its orthophoto rule is the one that applies
            self._check_aoi(self.aoi, units)
        if not self.has_ortho and not (len(self.images) > 1 and self.adjustment != "image"):
            raise ValueError("a mission without an orthophoto needs two or more images, "
                             "adjusted jointly")  # fmt: skip
        if not self.has_ortho and self.gcps is not None:
            raise ValueError("GCPs need an orthophoto for now: give one, or leave the GCPs "
                             "out")  # fmt: skip
        if any(i.ground is not None for i in self.images):
            self._check_growing()
        self._by_name = {u.name: u for u in units}
        return self

    def _check_growing(self) -> None:
        if any(i.ground is None for i in self.images):
            raise ValueError("every image of a mission that takes more has its own ground")
        if not self.has_ortho or self.gcps is not None:
            raise ValueError("a mission that takes more images needs an orthophoto, and no GCPs")
        if self.aoi is None and self.adjustment != "image":
            raise ValueError("a mission that takes more images adjusts each on its own")

    def _check_aoi(self, aoi: MissionAoi, units: list[Unit]) -> None:
        if (size := sum(a._bytes for a in aoi.areas)) > MAX_AREAS_BYTES:
            raise ValueError(f"the areas' geometry is {size} bytes, over {MAX_AREAS_BYTES}")
        _unique_ignoring_case([a.name for a in aoi.areas], "area")
        if not self.has_ortho:
            raise ValueError("an AOI mission needs an orthophoto")
        if self.adjustment == "joint":
            raise ValueError("an AOI mission adjusts each image on its own: leave adjustment "
                             "out or set it to image")  # fmt: skip
        if (n := len(self.images) * len(aoi.areas)) > MAX_IMAGES:
            raise ValueError(f"images times areas is {n}, over {MAX_IMAGES}")
        for u in units:
            if len(u.name) > 200:
                raise ValueError(f"{u.name[:60]}...: an image's and an area's names together "
                                 "are over 200 characters")  # fmt: skip

    @property
    def grows(self) -> bool:
        """Whether images are added to the mission as they come."""
        return self.images[0].ground is not None

    def growing(self, ground: Ground | None = None) -> Mission:
        """This mission as one that takes more images: each on its own ground. ``ground``:
        heights found for its images alone, which the mission itself then does not name."""
        own = ground or Ground()
        images = tuple(i.model_copy(update={"ground": own}) for i in self.images)
        less = {} if ground is None else {"dem": (), "geoid": None}
        return self._with(images=images, **less)

    def _with(self, **more: Any) -> Mission:
        """A copy with these fields, checked as a whole (the parts are not read again)."""
        return Mission(**{**dict(self), **more})

    def with_more(self, images: Sequence[MissionImage]) -> Mission:
        """A growing mission with those of ``images`` it has not yet; JobFullError when a
        job does not hold them all."""
        there = {i.name: i.path for i in self.images}
        if taken := [i.name for i in images if there.get(i.name, i.path) != i.path]:
            raise ValueError(f"the job has another image named {taken[0]}")
        every = (*self.images, *(i for i in images if i.name not in there))
        if len(every) * (1 if self.aoi is None else len(self.aoi.areas)) > MAX_GROWN:
            raise JobFullError(f"a job that grows holds at most {MAX_GROWN} images")
        return self._with(images=every)

    def joined(self, images: Sequence[MissionImage]) -> JobSpec:
        """What adds ``images`` to the job of this growing mission: their tasks, and the
        whole mission. JobFullError when the job does not hold them, and what their fetch
        will add to the mission."""
        whole = self.with_more(images)
        spec = whole.job_spec(fetch=True, only={i.name for i in images})
        unfetched = sum(map(whole.lacks, whole.images))
        if len(spec.payload.encode()) + unfetched * GROUND_BYTES > MAX_PAYLOAD_BYTES:
            raise JobFullError("the job holds no more images")
        return spec

    def lacks(self, image: MissionImage) -> bool:
        """Whether an image of a growing mission has ground still to be downloaded."""
        own = image.ground or Ground()
        return not (self.dem or own.dem) or (self.lacks_ortho and own.ortho is None)

    def log_of(self, unit: Unit, events: Sequence[str]) -> Sequence[str]:
        """The job's log as ``unit``'s report gives it: in a mission that grows, the
        entries of its image alone, so that a report stands when other images join."""
        if not self.grows:
            return events
        return [e for e in events if e.startswith((f"{unit.name}: ", f"{unit.image.name}: "))]

    def with_ground(self, image: str, ground: Ground) -> Mission:
        return self._with(images=tuple(
            i.model_copy(update={"ground": ground}) if i.name == image else i
            for i in self.images))  # fmt: skip

    def alone(self, name: str) -> Mission:
        """What the queue entry ``name`` is registered with: this mission, or, in one that
        grows, the image by itself on its own ground. KeyError for no such entry."""
        image = self.unit(name).image
        if (own := image.ground) is None:
            return self
        heights = {} if self.dem else {"dem": own.dem, "geoid": own.geoid}
        view = self.model_copy(update={"images": (image,), "ortho": self.ortho or own.ortho,
                                       **heights})  # fmt: skip
        view._by_name = {u.name: u for u in view._units()}
        return view

    def units(self) -> list[Unit]:
        """The mission's queue entries: each image, or each image's every area."""
        return list(self._by_name.values())

    def _units(self) -> list[Unit]:
        if self.aoi is None:
            return [Unit(i.name, i, None) for i in self.images]
        return [Unit(f"{i.name}@{a.name}", i, a) for i in self.images for a in self.aoi.areas]

    def with_settings(self, settings: Settings) -> Mission:
        """This mission with the system's defaults where it sets none of its own."""
        spec = self.ortho_export
        if spec is None:
            return self
        d = settings.ortho_export
        filled = spec.model_copy(update={
            # A mission that gives a no-data value means it: it is not masked then.
            "outside": spec.outside or ("nodata" if spec.nodata is not None else d.outside),
            "nodata": d.nodata if spec.nodata is None else spec.nodata,
            "format": spec.format or d.format,
        })  # fmt: skip
        return self.model_copy(update={"ortho_export": filled})

    def inputs(self) -> list[str]:
        """Every file the mission reads, as stored paths."""
        files = [p for i in self.images for p in (i.path, i.rpc) if p]
        for g in dict.fromkeys(i.ground for i in self.images if i.ground is not None):
            files += [p for p in (*g.dem, g.geoid, g.ortho) if p]
        extra = [p for p in (self.geoid, self.gcps.path if self.gcps else None) if p]
        ortho = [self.ortho] if self.ortho else []
        return [*files, *ortho, *self.dem, *extra]

    def unit(self, name: str) -> Unit:
        """The queue entry ``name``: an image, or an image's area."""
        found = self._by_name.get(name)
        if found is None:
            raise KeyError(f"no image {name} in the mission")
        return found

    def image(self, name: str) -> MissionImage:
        """The image of queue entry ``name``."""
        return self.unit(name).image

    def vendor_ce90(self, image: MissionImage) -> float:
        ce90 = image.vendor_ce90_m or self.vendor_ce90_m
        assert ce90 is not None  # noqa: S101 (checked in _check)
        return ce90

    @property
    def has_ortho(self) -> bool:
        """Whether the mission has an orthophoto: a file, or one to fetch from a saved
        connection."""
        return self.ortho is not None or self.ortho_connection is not None

    @property
    def joint(self) -> bool:
        """Whether the images are adjusted together."""
        default = "joint" if len(self.images) > 1 and self.aoi is None else "image"
        return (self.adjustment or default) == "joint"

    @property
    def tiled(self) -> bool:
        """Whether the images' matching may be split into tile batches: against an
        orthophoto, on whole images, and with automatic matching (a GCPs-alone fit has
        none to split)."""
        return (self.has_ortho and self.aoi is None
                and (self.gcps is None or self.gcps.mode != "only"))  # fmt: skip

    def match_batches_of(self, more: int = 0) -> int:
        """The tile batches each image's matching runs in (1: within ``register``): as
        many as asked, within the job's task limit, ``more`` other tasks an image counted."""
        if not self.tiled:
            return 1
        per_image = MAX_TASKS // len(self._by_name) - len(self._stages(Resource.CPU)) - more
        return max(1, min(self.match_batches, per_image))

    def _stages(self, where: Resource) -> tuple[StageSpec, ...]:
        """The image's stages after matching, registering on ``where``."""
        if self.joint:
            # Export, which clears the image's work folder, waits too: every image's adjust
            # task reads every image's part of the block.
            return (StageSpec(REGISTER, where),
                    StageSpec(ADJUST, Resource.CPU, whole_job=True),
                    StageSpec(EXPORT, Resource.CPU, whole_job=True))  # fmt: skip
        return StageSpec(REGISTER, where), StageSpec(EXPORT, Resource.CPU)

    @property
    def lacks_ortho(self) -> bool:
        """Whether its orthophoto is still to be fetched from its saved connection."""
        return self.ortho is None and self.ortho_connection is not None

    @property
    def to_fetch(self) -> bool:
        """Whether its heights or its orthophoto are still to be downloaded."""
        return not self.dem or self.lacks_ortho

    def payload(self) -> str:
        """The mission as its job carries it. Every field, defaults included: a worker of a
        later version reads the same mission. But match_batches only when it splits the
        images: a worker of the version before reads the rest, and at 1 it changes nothing.
        Nor the images' own ground, when they have none."""
        less: dict[str, Any] = {}
        if self.match_batches == 1:
            less["match_batches"] = True
        if not self.grows:
            less["images"] = {"__all__": {"ground"}}
        return self.model_dump_json(exclude=less)

    def job_spec(self, *, fetch: bool = False, only: Collection[str] | None = None) -> JobSpec:
        """The queue's job for this mission, carrying the mission as its payload. ``fetch``:
        the coordinator downloads the heights and the orthophoto it lacks, as a first
        stage; without, a mission that lacks them is refused. ``only``: with the tasks of
        these images alone, to add them to the job that has the others."""
        units = [u for u in self.units() if only is None or u.image.name in only]
        if self.grows:
            plans = [self.alone(u.name)._plan(fetch=fetch) for u in units]
        else:
            plans = [self._plan(fetch=fetch)] * len(units)
        images = tuple(ImageSpec(u.name, p[0]) for u, p in zip(units, plans, strict=True))
        batches = self.model_copy(update={"match_batches": plans[0][1]})
        return JobSpec(self.owner, images, batches.payload())

    def _plan(self, *, fetch: bool) -> tuple[tuple[StageSpec, ...], int]:
        """The stages of each of its images, and the tile batches their matching runs in."""
        if self.to_fetch and not fetch:
            raise ValueError("the mission's orthophoto is not fetched yet" if self.dem
                             else "the mission names no DEM tiles")  # fmt: skip
        where = _WHERE.get(self.route, Resource.GPU_PREFERRED)
        stages = self._stages(where)
        if (n := self.match_batches_of(more=int(self.to_fetch))) > 1:
            # A batch's tie points are the same whichever copy writes them: a straggler
            # may run twice.
            stages = (StageSpec(MATCH, where, tasks=n, spare=True), *stages)
        if self.to_fetch:
            stages = (StageSpec(FETCH, Resource.COORDINATOR), *stages)
        return stages, n
