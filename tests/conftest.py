from __future__ import annotations

import os

import pytest

from georeg.compute import select_device
from georeg.matching import route as route_mod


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
    """Tests see the default route and matcher (with its fallback), whatever the shell sets."""
    monkeypatch.delenv(route_mod.ENV_VAR, raising=False)
    monkeypatch.delenv(route_mod.MATCHER_ENV_VAR, raising=False)
