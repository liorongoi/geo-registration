from __future__ import annotations

import os

import pytest

from georeg.compute import select_device


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    has_gpu = select_device("auto").is_gpu
    network = os.environ.get("GEOREG_NETWORK_TESTS") == "1"
    for item in items:
        if "gpu" in item.keywords and not has_gpu:
            item.add_marker(pytest.mark.skip(reason="no CUDA or MPS device"))
        if "network" in item.keywords and not network:
            item.add_marker(pytest.mark.skip(reason="set GEOREG_NETWORK_TESTS=1"))
