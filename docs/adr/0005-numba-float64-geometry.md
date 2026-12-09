# 5. Geometry kernels in Numba, float64, on the CPU

Date: 2026-12-09 · Status: accepted

## Context

RPC projection runs on the hot path of every job: orthorectification projects a grid per
tile and every match check projects points. Plan §Performance names vectorised RPC
evaluation with Numba. The 3 m CE90 budget needs sub-0.01 px geometry, and Apple MPS has
no float64.

## Decision

- Geometry (RPC forward and inverse, and later the bias adjustment) runs in float64 on the
  CPU as Numba kernels (`parallel=True`, `cache=True`, `error_model="numpy"`), not as
  NumPy array expressions and not on the GPU.
- Measured on the 4-core CI machine with 1 M points: the NumPy version ran at 2 Mpt/s and
  GDAL's RPC transformer at 2.7 Mpt/s. The Numba kernels run at about 400 Mpt/s forward (near
  memory bandwidth) and 24 Mpt/s inverse. `geometry.rpc_forward` and `geometry.rpc_inverse`
  track them.
- Coverage runs set `NUMBA_DISABLE_JIT=1`, so the kernels run as Python and are traced. The
  other CI test jobs run the compiled kernels.

## Consequences

Numba and llvmlite (BSD) become runtime dependencies. The first call in a process compiles
the kernels (about a second); `cache=True` keeps the compiled code on disk afterwards, and
the installer can warm the cache. Numba must support each new Python and NumPy release
before we move to it.
