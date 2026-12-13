"""Shared settings and helpers for the geometry Numba kernels."""

from __future__ import annotations

import functools
import math
import threading
from collections.abc import Callable
from typing import Any

import numba
import numpy as np
from numpy.typing import ArrayLike, NDArray

F64 = NDArray[np.float64]
F32 = NDArray[np.float32]
Bool = NDArray[np.bool_]

# error_model="numpy": division by zero gives inf/NaN as in NumPy instead of raising, and
# the kernels skip the per-division checks. No nogil: the kernels already use every core.
_PARALLEL = numba.njit(parallel=True, cache=True, error_model="numpy")

#: One parallel kernel runs at a time in the process. Numba's "workqueue" threading layer
#: (the only one on macOS without OpenMP or TBB) aborts the whole process when two threads
#: launch parallel kernels at once, as a server's request threads, or a job's worker
#: threads, would. Holding the GIL does not prevent it.
PARALLEL_LOCK = threading.Lock()


def JIT(kernel: Callable[..., Any]) -> Callable[..., Any]:  # noqa: N802 (a decorator's name)
    """Compile ``kernel`` as a parallel Numba kernel that runs under :data:`PARALLEL_LOCK`.
    Call it from Python only, not from another kernel."""
    compiled = _PARALLEL(kernel)

    @functools.wraps(kernel)
    def run(*args: Any) -> Any:
        with PARALLEL_LOCK:
            return compiled(*args)

    return run


JIT_INLINE = numba.njit(inline="always", cache=True, error_model="numpy")


def flatten_broadcast(*arrays: ArrayLike) -> tuple[tuple[int, ...], list[F64]]:
    """Broadcast inputs together as float64 vectors of equal length.

    A scalar (such as one height for every point) becomes a zero-stride view rather than
    a full copy.
    """
    xs = [np.asarray(a, dtype=np.float64) for a in arrays]
    shape = np.broadcast_shapes(*(x.shape for x in xs))
    n = math.prod(shape)
    return shape, [
        np.broadcast_to(x.reshape(1), (n,)) if x.size == 1 and n != 1
        else np.ascontiguousarray(np.broadcast_to(x, shape)).reshape(-1)
        for x in xs
    ]  # fmt: skip
