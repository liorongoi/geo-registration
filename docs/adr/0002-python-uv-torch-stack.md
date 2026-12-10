# 2. Python 3.12+, uv, PyTorch with CUDA and MPS backends

Date: 2026-12-09 · Status: accepted

## Context

The engine uses learned matchers (PyTorch), GDAL through rasterio, and NumPy. Production
GPUs are NVIDIA (L40S); development runs on Lior's Apple Silicon Mac until an L40S is
available. Processing nodes run Linux or Windows.

## Decision

- Python 3.12 and newer; CI tests 3.12 and 3.13.
- uv for environments, with `uv.lock` committed and `--locked` in CI so every machine runs the
  same versions.
- PyTorch from PyPI. One `ComputeDevice` abstraction (`georeg.compute`) picks CUDA, then MPS,
  then CPU, and carries the precision policy: BF16 on CUDA GPUs that support it (L40S does),
  FP16 on MPS, FP32 on CPU.
- FFTs and anything precision-sensitive run in FP32 even on GPU; adjustment stays on CPU.
- GDAL and PROJ come bundled in the rasterio wheels, not from conda-forge (decided by Lior,
  2026-12-10). rasterio is pinned exactly, so Linux, Windows and macOS run the same GDAL and
  PROJ. `tests/unit/test_rpc.py` checks GDAL's forward and inverse RPC against our
  float64 model on every CI platform (Linux, Windows, macOS): 1e-6 px forward, 0.05 px
  inverse, so the platforms agree with each other within 0.05 px.

## Consequences

- Code written once runs on the Mac and the L40S. Mac timings are compared only with Mac
  baselines, never with the L40S.
- CUDA-only tools (TensorRT, Nsight, DCGM) are added when the L40S is available and must keep
  an MPS/CPU fallback.
- Windows CUDA wheels come from the PyTorch index, not PyPI; packaging for Windows workers is
  handled in Phase 6.
