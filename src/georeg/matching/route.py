"""Per-job matcher route: CPU or GPU, chosen once per job and never mixed inside it.

The plan (Phase 1) has two routes. The GPU route runs learned matchers; the CPU route runs
phase correlation and classical features first and learned matchers only on hard tiles.
A job picks one route at its start and keeps it for every tile, so its tie points come
from one matcher family and its results do not depend on which tiles happened to land
where.

The route comes from the job's request (``auto``, ``cpu`` or ``gpu``; ``$GEOREG_ROUTE``
when the job does not say). ``auto`` takes the GPU route when the job has a GPU and a GPU
matcher is available, otherwise the CPU route. Asking for a route that cannot run is an
error, not a silent fallback.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from georeg.compute import ComputeDevice
from georeg.geometry._kernels import F32
from georeg.matching.classical import TileMatches
from georeg.matching.cpu_route import match_tile_cpu

ENV_VAR: Final = "GEOREG_ROUTE"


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


def _cpu_matcher(_: ComputeDevice) -> TileMatcher:
    def match(eo: F32, ref: F32, eo_weight: F32 | None, ref_weight: F32 | None) -> TileMatches:
        return match_tile_cpu(eo, ref, eo_weight, ref_weight).matches

    return match


#: Matchers by route. The GPU route registers itself when the learned matchers land.
MATCHERS: dict[Route, RouteMatcher] = {Route.CPU: RouteMatcher("classical", _cpu_matcher)}


@dataclass(frozen=True, slots=True)
class JobRoute:
    """The route a job runs on, fixed for the whole job."""

    route: Route
    device: ComputeDevice
    #: Matcher family of this job's tie points.
    family: str
    match: TileMatcher

    def match_tile(
        self, eo: F32, ref: F32, eo_weight: F32 | None = None, ref_weight: F32 | None = None
    ) -> TileMatches:
        return self.match(eo, ref, eo_weight, ref_weight)


def choose_route(device: ComputeDevice, requested: str | None = None) -> JobRoute:
    """The route for a job on ``device``. Call once per job and use it for every tile."""
    request = (requested or os.environ.get(ENV_VAR) or "auto").strip().lower()
    if request == "auto":
        route = Route.GPU if device.is_gpu and Route.GPU in MATCHERS else Route.CPU
    else:
        try:
            route = Route(request)
        except ValueError:
            choices = ", ".join(r.value for r in Route)
            raise ValueError(f"unknown route {request!r}; expected auto, {choices}") from None
        if route is Route.GPU and not device.is_gpu:
            raise ValueError(f"the GPU route needs a GPU, but the job runs on {device}")
        if route not in MATCHERS:
            raise ValueError(f"the {route.value} route has no matcher yet")
    m = MATCHERS[route]
    return JobRoute(route, device, m.family, m.build(device))
