"""A registration mission: what a user submits, and the job the queue runs for it.

A mission names its images, the orthophoto, the DEM tiles (and geoid), the accuracy target
and the output folder, every file as a stored path under a named storage root
(:mod:`georeg.jobs.storage`). :meth:`Mission.job_spec` turns it into the queue's job: each
image runs two stages,

1. ``register`` (one task): orthorectify, match, fit the RPC bias, verify and grade
   (:func:`georeg.pipeline.register`), on a GPU worker unless the mission asks for the CPU
   route;
2. ``export`` (one task, CPU): write the corrected RPC and the QA JSON to the output folder
   (:mod:`georeg.jobs.registration`).

The mission travels with the job as its payload, in JSON, so every worker reads the same
mission from the queue.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import PurePosixPath
from typing import Annotated, Final, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from georeg.jobs.model import MAX_IMAGES, ImageSpec, JobSpec, Resource, StageSpec
from georeg.jobs.storage import normalize
from georeg.qa.grade import TARGET_RANGE_M

#: An owner's name, shown in logs and screens: no control characters.
NAME_PATTERN: Final = r"^[\w][\w .:@+-]{0,199}$"
#: An image's name, also its output folder's: no characters Windows refuses in a file name
#: (``:`` among them), and no space or dot at the end, which Windows drops.
IMAGE_NAME_PATTERN: Final = r"^[\w](?:[\w .@+-]{0,198}[\w@+-])?$"
_WINDOWS_RESERVED: Final = re.compile(r"(?i)con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]")
#: The DEM tiles one mission may name.
MAX_DEM_TILES: Final = 10_000

REGISTER: Final = "register"
EXPORT: Final = "export"


def _stored(value: str) -> str:
    return normalize(value)


#: A file as ``root:relative/path`` (see :mod:`georeg.jobs.storage`), kept in its one
#: stored form.
StoredPath = Annotated[str, AfterValidator(_stored)]
Name = Annotated[str, Field(pattern=NAME_PATTERN)]
PositiveM = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MissionImage(_Model):
    """One image of the mission."""

    path: StoredPath
    #: Unique within the mission, ignoring case; the image's file name without its suffix
    #: by default. Its outputs go in a folder of this name.
    name: Annotated[str, Field(pattern=IMAGE_NAME_PATTERN)] | None = None
    #: An ``_RPC.TXT``-style sidecar to read the RPC from, if not the image's own.
    rpc: StoredPath | None = None
    #: The supplier's stated CE90 for this image, if not the mission's.
    vendor_ce90_m: PositiveM | None = None
    #: An EROS C image (graded F: not registered).
    eros_c: bool = False

    @property
    def label(self) -> str:
        return self.name or PurePosixPath(self.path.partition(":")[2]).stem


class Mission(_Model):
    owner: Name
    images: Annotated[tuple[MissionImage, ...], Field(min_length=1, max_length=MAX_IMAGES)]
    ortho: StoredPath
    dem: Annotated[tuple[StoredPath, ...], Field(min_length=1, max_length=MAX_DEM_TILES)]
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

    @model_validator(mode="after")
    def _check(self) -> Self:
        for i in self.images:
            if _WINDOWS_RESERVED.fullmatch(i.label.split(".")[0].rstrip()):
                raise ValueError(f"{i.label}: a name Windows reserves for a device; give the "
                                 "image another name")  # fmt: skip
            if not re.fullmatch(IMAGE_NAME_PATTERN, i.label):
                raise ValueError(f"{i.path}: give the image a name (letters, digits, spaces "
                                 "and . @ + -, ending in a letter or digit)")  # fmt: skip
        # Output folders are named after the images, and Windows and macOS ignore case.
        counts = Counter(i.label.casefold() for i in self.images)
        if repeated := [i.label for i in self.images if counts[i.label.casefold()] > 1]:
            raise ValueError("image names must be unique, ignoring case; repeated: "
                             + ", ".join(repeated[:5]))  # fmt: skip
        if self.vendor_ce90_m is None and any(i.vendor_ce90_m is None for i in self.images):
            raise ValueError("give vendor_ce90_m for the mission or for every image")
        return self

    def image(self, name: str) -> MissionImage:
        found = next((i for i in self.images if i.label == name), None)
        if found is None:
            raise KeyError(f"no image {name} in the mission")
        return found

    def vendor_ce90(self, image: MissionImage) -> float:
        ce90 = image.vendor_ce90_m or self.vendor_ce90_m
        assert ce90 is not None  # noqa: S101 (checked in _check)
        return ce90

    def job_spec(self) -> JobSpec:
        """The queue's job for this mission, carrying the mission as its payload."""
        where = Resource.CPU if self.route == "cpu" else Resource.GPU
        stages = (StageSpec(REGISTER, where), StageSpec(EXPORT, Resource.CPU))
        images = tuple(ImageSpec(i.label, stages) for i in self.images)
        # Every field, defaults included: a worker of a later version reads the same mission.
        return JobSpec(self.owner, images, self.model_dump_json())

    @classmethod
    def from_payload(cls, payload: str) -> Mission:
        return cls.model_validate_json(payload)
