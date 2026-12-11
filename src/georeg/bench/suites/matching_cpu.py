"""CPU-route matcher benchmarks on one 1024 x 1024 tile pair: SIFT with MAGSAC++,
phase-correlation pre-alignment, the two together, the same with CFOG templates, and CFOG
sub-pixel refinement of given matches.

The CPU route (plan, Phase 1) is measured on the Windows VMs with 8 and 16 threads; this is
the classical step of it.
"""

from __future__ import annotations

import cv2
import torch

from georeg.bench.registry import BenchContext, Workload, register
from georeg.geometry._kernels import F32
from georeg.geometry.synthetic import shifted_pair, texture
from georeg.matching.cfog import describe, refine
from georeg.matching.classical import sift_match
from georeg.matching.cpu_route import match_tile_cfog, match_tile_cpu
from georeg.matching.prealign import prealign


@register("matching.sift_tile", "SIFT, ratio test and MAGSAC++ affine for one tile pair (CPU).")
def sift_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024
    big = texture((size + 64, size + 64), seed=7)
    eo = big[32 : 32 + size, 32 : 32 + size]
    ref = big[37 : 37 + size, 29 : 29 + size]  # a (3, -5) px offset

    def run() -> object:
        return sift_match(eo, ref)

    return Workload(
        run,
        items=size * size / 1e6,
        unit="Mpx",
        params={"tile": size, "threads": cv2.getNumThreads()},
    )


def _offset_pair(size: int) -> tuple[F32, F32]:
    """EO and orthophoto tiles with orthophoto position = EO position + offset, beyond
    SIFT's 32 px search radius: (141, -57) px on a full tile and (45, -38) px on a quick
    one, whose pre-alignment finds shifts only up to 128 px (half of 256 / 4, times 4)."""
    dx, dy = (141, -57) if size >= 1024 else (45, -38)
    return shifted_pair(size, dx, dy, seed=7)


@register("matching.prealign_tile", "Phase-correlation pre-alignment of one tile pair (CPU).")
def prealign_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024
    eo, ref = _offset_pair(size)

    def run() -> object:
        return prealign(eo, ref)

    return Workload(run, items=size * size / 1e6, unit="Mpx", params={"tile": size})


@register(
    "matching.cpu_route_tile",
    "CPU route with SIFT (its fallback) for one tile pair: pre-alignment and SIFT.",
)
def cpu_route_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024
    eo, ref = _offset_pair(size)

    def run() -> object:
        return match_tile_cpu(eo, ref)

    return Workload(
        run,
        items=size * size / 1e6,
        unit="Mpx",
        params={"tile": size, "threads": cv2.getNumThreads()},
    )


@register(
    "matching.cfog_route_tile",
    "CPU route for one tile pair with CFOG: pre-alignment and edge templates (job device).",
)
def cfog_route_tile(ctx: BenchContext) -> Workload:
    size = 256 if ctx.quick else 1024
    eo, ref = _offset_pair(size)
    device = ctx.device.torch_device

    def run() -> object:
        return match_tile_cfog(eo, ref, device=device)

    return Workload(
        run,
        items=size * size / 1e6,
        unit="Mpx",
        params={"tile": size, "device": str(device), "threads": torch.get_num_threads()},
    )


@register(
    "matching.cfog_refine",
    "Sub-pixel CFOG refinement of 2,000 matches on described tiles (job device).",
)
def cfog_refine(ctx: BenchContext) -> Workload:
    size, n = (256, 200) if ctx.quick else (1024, 2000)
    eo, ref = shifted_pair(size, 3, -5, seed=7)
    device = ctx.device.torch_device
    tiles = describe(eo, ref, device=device)
    gen = torch.Generator().manual_seed(0)
    pa = (torch.rand(n, 2, generator=gen) * (size - 64) + 32).to(device)
    pb = pa + torch.tensor([3.0, -5.0], device=device)

    def run() -> object:
        return refine(tiles, pa, pb)

    return Workload(
        run,
        items=n / 1e3,
        unit="kmatch",
        params={
            "tile": size,
            "matches": n,
            "device": str(device),
            "threads": torch.get_num_threads(),
        },
    )
