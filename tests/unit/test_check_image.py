"""The container image check (NFR-OPS-010): what it calls a fault, without Docker."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def _tool() -> ModuleType:
    path = Path(__file__).parents[2] / "tools" / "check_image.py"
    spec = importlib.util.spec_from_file_location("check_image", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _tool()
GOOD_CONFIG = {"User": "1001:0", "Entrypoint": ["georeg", "worker"]}
GOOD_PROBE = {
    "uid": check.RANDOM_UID, "gid": 0,
    "writable": {"HOME": True, "NUMBA_CACHE_DIR": True},
    "world_writable": [], "import_failed": {},
}  # fmt: skip


def test_an_image_as_openshift_needs_it_passes() -> None:
    assert check.config_problems(GOOD_CONFIG) == []
    assert check.probe_problems(GOOD_PROBE) == []


@pytest.mark.parametrize(
    ("config", "fault"),
    [
        ({"User": ""}, "numeric non-root"),
        ({"User": "root"}, "numeric non-root"),
        ({"User": "0:0"}, "numeric non-root"),
        ({"User": "1001"}, "group must be 0"),
        ({"User": "1001:1001"}, "group must be 0"),
        ({"Entrypoint": ["sh"]}, "entrypoint"),
    ],
)
def test_the_image_settings_openshift_refuses_are_named(config: dict, fault: str) -> None:
    problems = check.config_problems(GOOD_CONFIG | config)
    assert any(fault in p for p in problems), problems


@pytest.mark.parametrize(
    ("probe", "fault"),
    [
        ({"uid": 1001}, "ran as"),
        ({"writable": {"HOME": False, "NUMBA_CACHE_DIR": True}}, "HOME is not writable"),
        ({"world_writable": ["/opt/georeg/.lock"]}, "world-writable: /opt/georeg/.lock"),
        ({"import_failed": {"rasterio": "ImportError()"}}, "import rasterio failed"),
    ],
)
def test_what_a_random_user_meets_is_named(probe: dict, fault: str) -> None:
    problems = check.probe_problems(GOOD_PROBE | probe)
    assert any(fault in p for p in problems), problems
