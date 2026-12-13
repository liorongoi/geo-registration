"""The parallel Numba kernels under concurrent callers."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numba
import numpy as np
import pytest

from georeg.geometry import _kernels
from georeg.preprocess import radiometry

# Eight threads launch one parallel kernel at once, as a server's tile requests do.
_CONCURRENT = textwrap.dedent("""
    import threading
    import numpy as np
    import numba
    from georeg.preprocess import radiometry

    img = np.random.default_rng(1).random((512, 512), dtype=np.float32)
    def run():
        out = np.empty_like(img)
        for _ in range(50):
            radiometry._stretch(img, 0.1, 1.2, out)
    threads = [threading.Thread(target=run) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(numba.threading_layer())
""")


@pytest.mark.skipif(os.environ.get("NUMBA_DISABLE_JIT") == "1", reason="needs the compiled kernels")
def test_parallel_kernels_survive_concurrent_threads_on_the_workqueue_layer() -> None:
    # The workqueue layer is the only one on macOS without OpenMP or TBB, and it aborts
    # the process on concurrent launches unless the kernels take turns.
    env = os.environ | {"NUMBA_THREADING_LAYER": "workqueue", "NUMBA_NUM_THREADS": "4"}
    done = subprocess.run(  # noqa: S603 (this interpreter, a fixed script)
        [sys.executable, "-c", _CONCURRENT], env=env, capture_output=True, text=True,
        timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "workqueue"


def test_parallel_kernels_skip_the_lock_on_a_thread_safe_layer() -> None:
    # The first launch decides; the suite's layer here is whatever Numba picked.
    img = np.ones((4, 4), np.float32)
    radiometry._stretch(img, 0.0, 1.0, np.empty_like(img))
    expected = os.environ.get("NUMBA_DISABLE_JIT") != "1" and numba.threading_layer() == "workqueue"
    assert _kernels._take_lock is expected
