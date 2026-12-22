from __future__ import annotations

import os
import shutil
import tempfile

import pytest

from georeg.compute import select_device
from georeg.matching import learned
from georeg.matching import route as route_mod


def pytest_configure(config: pytest.Config) -> None:
    """Servers the tests start keep their state in a folder of this run, never in the
    account's own."""
    folder = tempfile.mkdtemp(prefix="georeg-tests-")
    os.environ["XDG_DATA_HOME"] = os.environ["LOCALAPPDATA"] = folder
    config.add_cleanup(lambda: shutil.rmtree(folder, ignore_errors=True))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    has_gpu = select_device("auto").is_gpu
    network = os.environ.get("GEOREG_NETWORK_TESTS") == "1"
    for item in items:
        if "gpu" in item.keywords and not has_gpu:
            item.add_marker(pytest.mark.skip(reason="no CUDA or MPS device"))
        if "network" in item.keywords and not network:
            item.add_marker(pytest.mark.skip(reason="set GEOREG_NETWORK_TESTS=1"))


@pytest.fixture(autouse=True)
def _no_route_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests see the default route and matcher (with its fallback), whatever the shell sets,
    and no fetched matcher weights, so ``auto`` keeps the CPU route on GPU machines
    (test_learned reads ``$GEOREG_WEIGHTS`` at collection)."""
    monkeypatch.delenv(route_mod.ENV_VAR, raising=False)
    monkeypatch.delenv(route_mod.MATCHER_ENV_VAR, raising=False)
    monkeypatch.delenv(learned.WEIGHTS_ENV, raising=False)
