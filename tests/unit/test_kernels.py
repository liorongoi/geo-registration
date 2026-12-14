"""The parallel Numba kernels under concurrent callers."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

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

    img = np.random.default_rng(1).random((128, 128), dtype=np.float32)
    def run():
        out = np.empty_like(img)
        for _ in range(20):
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
    # See georeg.geometry._kernels.PARALLEL_LOCK.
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
    assert _kernels._take_lock is _kernels._workqueue()


def test_a_forked_child_gets_a_free_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    held = _kernels.PARALLEL_LOCK
    monkeypatch.setattr(_kernels, "PARALLEL_LOCK", held)
    with held:  # a parent thread inside a kernel when the process forks
        _kernels._reset_lock_in_child()
        assert _kernels.PARALLEL_LOCK is not held
        assert not _kernels.PARALLEL_LOCK.locked()


@pytest.mark.parametrize("take", [True, False])
def test_kernels_follow_the_decided_layer(take: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_kernels, "_take_lock", take)
    img = np.full((4, 4), 0.5, np.float32)
    out = np.empty_like(img)
    radiometry._stretch(img, 0.0, 1.0, out)
    np.testing.assert_allclose(out, 0.5)
    assert _kernels._take_lock is take  # decided once, not again


def test_the_lock_stays_undecided_until_a_layer_is_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A launch that started no threads loads no layer: the next launch decides, under the
    lock meanwhile (it was turned off for good, unsafe on the workqueue layer)."""

    def unloaded() -> str:
        raise ValueError("Threading layer is not initialized.")

    monkeypatch.setattr(_kernels, "threading_layer", unloaded)
    monkeypatch.setattr(_kernels.numba.config, "DISABLE_JIT", False)
    assert _kernels._workqueue() is None
    monkeypatch.setattr(_kernels.numba.config, "DISABLE_JIT", True)
    assert _kernels._workqueue() is False
