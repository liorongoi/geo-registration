"""Per-job matcher route: CPU or GPU, chosen once per job and never mixed inside it.

The plan (Phase 1) has two routes. The GPU route runs learned matchers; the CPU route runs
phase correlation and classical features first and learned matchers only on hard tiles.
A job picks one route at its start and keeps it for every tile, so its tie points come
from one matcher family and its results do not depend on which tiles happened to land
where.

The route comes from the job's request (``auto``, ``cpu`` or ``gpu``; ``$GEOREG_ROUTE``
when the job does not say). ``auto`` takes the CPU route until a GPU matcher beats it on
the benchmark scenes (``AUTO_GPU``); then the GPU route when the job has a GPU and the
matcher weights. Asking for a route that cannot run is an
error, not a silent fallback.

A route can offer several matchers, each of one family; the job's request names one,
else ``$GEOREG_MATCHER`` if the chosen route offers it, else the route's first. (The
variable is a preference, so that setting it for CPU jobs does not break GPU ones.) The
verifier then measures with a family the matcher is not.

The CPU route leads with CFOG and falls back to SIFT: when the job names no matcher (and
``$GEOREG_MATCHER`` none), a run that grades D or F is run again with the next matcher
on the route's list and the better result is kept. On real scenes (La Crau, Kumaon
Himalaya, Cartosat-3; 11 Dec) CFOG gave a 23-40% better CE90 wherever it solved, and
turned SIFT's D into A or B on high relief; SIFT still solves on very small grids where
CFOG finds nothing. The second run costs time only on a poor result. See :func:`fallback_route`.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from georeg.compute import ComputeDevice
from georeg.geometry._kernels import F32
from georeg.matching import roma
from georeg.matching.classical import TileMatches
from georeg.matching.cpu_route import match_tile_cfog, match_tile_cpu
from georeg.matching.learned import LearnedModels, match_tile_learned, weights_missing

ENV_VAR: Final = "GEOREG_ROUTE"
MATCHER_ENV_VAR: Final = "GEOREG_MATCHER"
#: The GPU route's matcher for steep terrain (the pipeline's fallback there).
ROMA: Final = "roma"


class Route(StrEnum):
    CPU = "cpu"
    GPU = "gpu"


#: A route's matcher for one tile pair: (eo, ref, eo_weight, ref_weight) -> tie points.
TileMatcher = Callable[[F32, F32, F32 | None, F32 | None], TileMatches]


@dataclass(frozen=True, slots=True)
class RouteMatcher:
    """How a route matches tiles."""

    #: Matcher family of the route's tie points (the verifier must use another one).
    family: str
    #: Builds the tile matcher for the job's device, so a GPU matcher runs where the job
    #: runs (``cuda:1`` stays ``cuda:1``).
    build: Callable[[ComputeDevice], TileMatcher]
    #: What it lacks to run here (a learned matcher needs its fetched weights), or None.
    missing: Callable[[], str | None] = lambda: None
    #: Whether the route may take it on its own (first choice or fallback); if not, it
    #: runs only when named, or as the pipeline's steep-terrain fallback.
    automatic: bool = True
    #: Whether it computes on the job's device (SIFT runs on the CPU whatever the device).
    on_device: bool = True


def _sift_matcher(_: ComputeDevice) -> TileMatcher:
    def match(eo: F32, ref: F32, eo_weight: F32 | None, ref_weight: F32 | None) -> TileMatches:
        return match_tile_cpu(eo, ref, eo_weight, ref_weight).matches

    return match


def _cfog_matcher(device: ComputeDevice) -> TileMatcher:
    dev = device.torch_device

    def match(eo: F32, ref: F32, eo_weight: F32 | None, ref_weight: F32 | None) -> TileMatches:
        return match_tile_cfog(eo, ref, eo_weight, ref_weight, device=dev).matches

    return match


def _roma_matcher(device: ComputeDevice) -> TileMatcher:
    model = roma.load(device)  # once per job
    dev = device.torch_device

    def match(eo: F32, ref: F32, eo_weight: F32 | None, ref_weight: F32 | None) -> TileMatches:
        return roma.match_tile_roma(eo, ref, eo_weight, ref_weight, model=model, device=dev)

    return match


def _aliked_matcher(device: ComputeDevice) -> TileMatcher:
    models = LearnedModels.load(device)  # once per job

    def match(eo: F32, ref: F32, eo_weight: F32 | None, ref_weight: F32 | None) -> TileMatches:
        return match_tile_learned(eo, ref, eo_weight, ref_weight, models=models)

    return match


#: Matchers by route and name; a route's first is its default.
MATCHERS: dict[Route, dict[str, RouteMatcher]] = {
    Route.CPU: {
        "cfog": RouteMatcher("area", _cfog_matcher),
        "sift": RouteMatcher("classical", _sift_matcher, on_device=False),
    },
    Route.GPU: {
        "aliked-lightglue": RouteMatcher(
            "learned",
            _aliked_matcher,
            missing=weights_missing,
        ),
        # Steep terrain only: about twenty times slower than CFOG (see georeg.matching.roma).
        ROMA: RouteMatcher(
            "learned",
            _roma_matcher,
            missing=roma.missing,
            automatic=False,
        ),
    },
}

#: Whether ``auto`` may take the GPU route (see :func:`choose_route`).
AUTO_GPU: bool = False


def _available(route: Route) -> bool:
    """Whether the route can run here: its default (first) matcher can."""
    return next(iter(MATCHERS[route].values())).missing() is None


@dataclass(frozen=True, slots=True)
class JobRoute:
    """The route a job runs on, fixed for the whole job."""

    route: Route
    device: ComputeDevice
    #: Name of the matcher, as ``MATCHERS`` lists it.
    matcher: str
    #: Matcher family of this job's tie points.
    family: str
    match: TileMatcher
    #: The matcher to run again with when this one grades poorly: the next one the route
    #: offers, when the job left the choice to the route (None when it chose one).
    fallback: str | None = None
    #: Whether the job named its route or matcher (else ``auto`` chose both).
    requested: bool = False
    #: Whether the matcher computes on the job's device (see ``RouteMatcher.on_device``).
    on_device: bool = True

    @property
    def matches_on_gpu(self) -> bool:
        """Whether tile matching runs on a GPU, leaving the CPU free meanwhile."""
        return self.on_device and self.device.is_gpu

    def match_tile(
        self, eo: F32, ref: F32, eo_weight: F32 | None = None, ref_weight: F32 | None = None
    ) -> TileMatches:
        return self.match(eo, ref, eo_weight, ref_weight)


def choose_route(
    device: ComputeDevice, requested: str | None = None, matcher: str | None = None
) -> JobRoute:
    """The route for a job on ``device``. Call once per job and use it for every tile."""
    request = (requested or os.environ.get(ENV_VAR) or "auto").strip().lower()
    if request == "auto":
        # The CPU route until a GPU matcher beats it on the benchmark scenes: ALIKED +
        # LightGlue found 8-20x more tie points but a worse CE90 than CFOG on four of five
        # (La Crau 3.7-3.9 m vs 2.1-2.2 m; 11 Dec). The GPU route runs when asked for.
        route = Route.GPU if device.is_gpu and AUTO_GPU and _available(Route.GPU) else Route.CPU
    else:
        try:
            route = Route(request)
        except ValueError:
            choices = ", ".join(r.value for r in Route)
            raise ValueError(f"unknown route {request!r}; expected auto, {choices}") from None
        if route is Route.GPU and not device.is_gpu:
            raise ValueError(f"the GPU route needs a GPU, but the job runs on {device}")
    offered = list(MATCHERS[route])
    env = os.environ.get(MATCHER_ENV_VAR, "").strip().lower()
    name = (matcher or "").strip().lower() or (env if env in offered else "")
    if not name:  # the route's choice: its first matcher, then down its list
        return _job(route, device, offered[0], _next(route, offered[0]), request != "auto")
    if name not in offered:
        raise ValueError(f"the {route.value} route has no matcher {name!r}; "
                         f"expected {', '.join(offered)}")  # fmt: skip
    return _job(route, device, name, None, requested=True)


def _next(route: Route, name: str) -> str | None:
    """The automatic matcher after ``name`` on the route's list, if any."""
    offered = list(MATCHERS[route])
    later = offered[offered.index(name) + 1 :]
    return next((n for n in later if MATCHERS[route][n].automatic), None)


def _job(
    route: Route, device: ComputeDevice, name: str, fallback: str | None, requested: bool
) -> JobRoute:
    m = MATCHERS[route][name]
    if (lacks := m.missing()) is not None:
        raise ValueError(f"the {route.value} route's matcher {name!r} needs {lacks}")
    build = m.build(device)
    return JobRoute(route, device, name, m.family, build, fallback, requested, m.on_device)


def fallback_route(job: JobRoute) -> JobRoute | None:
    """The route to run again with when ``job`` grades poorly (see ``JobRoute.fallback``),
    with the next fallback after it, if the route has one."""
    if job.fallback is None:
        return None
    return _job(job.route, job.device, job.fallback, _next(job.route, job.fallback), job.requested)
