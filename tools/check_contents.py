"""Check that an installed georeg holds each feature a release promises: its server code and
its part of the built web app, which a stale web build or a missed package would lack.

Run it with the installed copy's own Python, with ``GEOREG_WEIGHTS`` set as its services
have it. It reads only installed files, so it needs no repository, database or network.

Usage: ``python -I tools/check_contents.py [--per-user]``
"""

from __future__ import annotations

import importlib
import sys
from importlib import metadata, resources
from typing import Final

#: Feature: a module of the server, and words only that feature shows in the web app
#: (web/src/i18n/en.json).
FEATURES: Final = {
    "map services": ("georeg.coordinator.connections", "Map services"),
    "images found in folders": ("georeg.coordinator.find_images", "Find images in subfolders"),
    "online DEM": ("georeg.coordinator.height_source", "Copernicus GLO-30"),
    "satellite orthophoto": (
        "georeg.coordinator.basemap_reference",
        "Before you use the satellite map as the orthophoto",
    ),
}
#: Those of the per-user Windows install alone; the port is chosen outside the web app.
PER_USER: Final = {
    "browsing this PC": ("georeg.own_folders", "Browse this PC"),
    "the port choice": ("georeg.deploy.desktop", None),
}


def missing(per_user: bool = False) -> list[str]:
    """What this georeg lacks of what it should hold."""
    built = resources.files("georeg.coordinator").joinpath("static", "assets")
    scripts = [f.read_text("utf-8") for f in built.iterdir() if f.name.endswith(".js")]
    found = []
    for feature, (module, words) in (FEATURES | (PER_USER if per_user else {})).items():
        try:
            importlib.import_module(module)
        except ImportError as exc:
            found.append(f"{feature}: {exc}")
        if words is not None and not any(words in s for s in scripts):
            found.append(f"{feature}: not in the web app")
    from georeg.matching.learned import weights_missing  # noqa: PLC0415 (after the modules)

    return [*found, *filter(None, [weights_missing()])]


def main(argv: list[str]) -> int:
    per_user = "--per-user" in argv
    lacks = missing(per_user)
    for line in lacks:
        print(f"missing: {line}", file=sys.stderr)
    if not lacks:
        names = [*FEATURES, *(PER_USER if per_user else ()), "the matcher weights"]
        print(f"georeg {metadata.version('georeg')} holds: {', '.join(names)}")
    return 1 if lacks else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
