"""Canary benchmarks for Phase 0.

They exercise the building blocks every later stage depends on: raw GPU throughput in
the matcher precision, host-to-device tile transfer, batched phase correlation, and
windowed reads from a tiled GeoTIFF. Engine benchmarks join them from Phase 1.
"""

from __future__ import annotations

import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin
from rasterio.windows import Window

from georeg.bench.registry import BenchContext, Workload, register
from georeg.matching.phasecorr import phase_correlate

_SEED = 20261209


@register(
    "compute.matmul", "Dense matmul in the matcher precision (FP16/BF16 on GPU, FP32 on CPU)."
)
def matmul(ctx: BenchContext) -> Workload:
    dev = ctx.device
    n = (512 if ctx.quick else 4096) if dev.is_gpu else (256 if ctx.quick else 1024)
    gen = torch.Generator(device="cpu").manual_seed(_SEED)
    a = torch.randn(n, n, generator=gen).to(dev.torch_device, dev.half_dtype)
    b = torch.randn(n, n, generator=gen).to(dev.torch_device, dev.half_dtype)

    def run() -> object:
        return a @ b

    return Workload(
        run, items=2 * n**3 / 1e12, unit="TFLOP", params={"n": n, "dtype": str(dev.half_dtype)}
    )


@register(
    "io.h2d_tiles",
    "Copy a batch of 512 x 512 FP16 tiles from pinned host memory to the GPU.",
    requires_gpu=True,
)
def h2d_tiles(ctx: BenchContext) -> Workload:
    dev = ctx.device
    batch = 8 if ctx.quick else 64
    host = torch.empty(batch, 512, 512, dtype=torch.float16)
    if dev.kind.value == "cuda":
        host = host.pin_memory()
    host.uniform_()
    target = torch.empty_like(host, device=dev.torch_device)

    def run() -> object:
        return target.copy_(host, non_blocking=True)

    return Workload(run, items=batch, unit="tiles", params={"batch": batch, "tile": 512})


@register("match.phasecorr_256", "Batched phase correlation of 256 x 256 tiles, sub-pixel.")
def phasecorr_256(ctx: BenchContext) -> Workload:
    dev = ctx.device
    batch = 8 if ctx.quick else 64
    gen = torch.Generator(device="cpu").manual_seed(_SEED)
    ref = torch.randn(batch, 256, 256, generator=gen)
    mov = torch.roll(ref, shifts=(3, -5), dims=(-2, -1))
    ref, mov = ref.to(dev.torch_device), mov.to(dev.torch_device)

    def run() -> object:
        return phase_correlate(ref, mov).shift

    return Workload(run, items=batch, unit="tiles", params={"batch": batch, "tile": 256})


def _write_tiled_geotiff(path: Path, size: int, tile: int, rng: np.random.Generator) -> None:
    """A uint16 tiled, deflate-compressed GeoTIFF that compresses like real imagery."""
    profile = {
        "driver": "GTiff",
        "width": size,
        "height": size,
        "count": 1,
        "dtype": "uint16",
        "tiled": True,
        "blockxsize": tile,
        "blockysize": tile,
        "compress": "deflate",
        "predictor": 2,
        # A real georeference (UTM 36N, 0.5 m pixels) so GDAL treats it like imagery.
        "crs": "EPSG:32636",
        "transform": from_origin(700_000.0, 3_500_000.0, 0.5, 0.5),
    }
    yy, xx = np.mgrid[0:tile, 0:tile].astype(np.uint16)
    gradient = yy + xx
    with rasterio.open(path, "w", **profile) as dst:
        for row in range(0, size, tile):
            for col in range(0, size, tile):
                noise = rng.integers(0, 64, (tile, tile), dtype=np.uint16)
                block = (gradient + np.uint16((row + col) % 4096)) % np.uint16(4096) + noise
                dst.write(block, 1, window=Window(col, row, tile, tile))


@register("io.cog_window_read", "Random 512 x 512 windowed reads from a tiled uint16 GeoTIFF.")
def cog_window_read(ctx: BenchContext) -> Workload:
    size = 2048 if ctx.quick else 8192
    tile, reads = 512, (8 if ctx.quick else 32)
    rng = np.random.default_rng(_SEED)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="georeg-bench-")))
        path = tmp / "synthetic.tif"
        _write_tiled_geotiff(path, size, tile, rng)
        # Block cache off: every read decodes from the file, as a first pass over an image
        # would. With the cache on, repeated windows would only measure memcpy.
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=0))
        src = stack.enter_context(rasterio.open(path))
        offsets = rng.integers(0, size // tile, size=(reads, 2)) * tile

        def run() -> object:
            total = 0
            for r, c in offsets:
                total += int(src.read(1, window=Window(int(c), int(r), tile, tile))[0, 0])
            return total

        close = stack.pop_all().close  # ownership passes to the Workload
    return Workload(
        run,
        items=reads,
        unit="tiles",
        close=close,
        params={"size": size, "tile": tile, "reads": reads, "compress": "deflate", "cache": "off"},
    )
