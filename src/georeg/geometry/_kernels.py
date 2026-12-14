"""Shared settings and helpers for the geometry Numba kernels."""

from __future__ import annotations

import math
import os
import sys
import threading
from collections.abc import Callable
from typing import Any

import numba
import numpy as np
from numba.np.ufunc.parallel import threading_layer
from numpy.typing import ArrayLike, NDArray

F64 = NDArray[np.float64]
F32 = NDArray[np.float32]
Bool = NDArray[np.bool_]

# error_model="numpy": division by zero gives inf/NaN as in NumPy instead of raising, and
# the kernels skip the per-division checks. No nogil: the kernels already use every core.
_PARALLEL = numba.njit(parallel=True, cache=True, error_model="numpy")

#: One parallel kernel runs at a time in the process on Numba's "workqueue" threading layer
#: (the only one on macOS without OpenMP or TBB): it aborts the whole process when two
#: threads launch parallel kernels at once, as a server's request threads would. Holding
#: the GIL does not prevent it. OpenMP and TBB are thread-safe and run without the lock.
PARALLEL_LOCK = threading.Lock()
#: Whether kernels take the lock: unknown (None) until the first launch picks the layer.
_take_lock: bool | None = None


def _reset_lock_in_child() -> None:
    global PARALLEL_LOCK  # noqa: PLW0603 (a forked child must not inherit a held lock)
    PARALLEL_LOCK = threading.Lock()


if sys.platform != "win32":  # pragma: no branch (Windows has no fork)
    os.register_at_fork(after_in_child=_reset_lock_in_child)


def _workqueue() -> bool | None:
    """Whether the threading layer is workqueue (never with NUMBA_DISABLE_JIT); None while
    no layer is loaded yet (a launch that started no threads), so a later launch decides."""
    if numba.config.DISABLE_JIT:  # type: ignore[attr-defined]
        return False
    try:
        return bool(threading_layer() == "workqueue")  # type: ignore[no-untyped-call]
    except ValueError:
        return None


def JIT(kernel: Callable[..., Any]) -> Callable[..., Any]:  # noqa: N802 (a decorator's name)
    """Compile ``kernel`` as a parallel Numba kernel that runs under :data:`PARALLEL_LOCK`
    on the workqueue layer. Call it from Python only, not from another kernel."""
    compiled = _PARALLEL(kernel)

    def run(*args: Any, **kwargs: Any) -> Any:
        global _take_lock  # noqa: PLW0603 (decided once, at the first launch)
        if _take_lock is False:
            return compiled(*args, **kwargs)
        with PARALLEL_LOCK:
            out = compiled(*args, **kwargs)
            if _take_lock is None:
                _take_lock = _workqueue()
            return out

    run.__doc__ = kernel.__doc__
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
