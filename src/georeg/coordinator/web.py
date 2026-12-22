"""The web app's files, served by the coordinator (plan, Phase 3).

The app is built from ``web/`` (``npm run build``) into this package's ``static`` folder,
which the wheel carries; a source checkout that has not built it serves a page saying so.
The app is served under ``/app/`` and ``/`` leads there; the API keeps its own paths.

Every file goes out with a Content-Security-Policy that allows only this server's own
scripts, styles, images and connections, and a page from elsewhere cannot frame it. The one
exception is the map's online basemaps (:data:`BASEMAPS`, allowed by Lior for now, 13 Dec
2026): their tile servers may serve images. ``georeg serve --no-basemap`` turns them off,
for an air-gapped site, and then the app loads nothing from the internet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final, TypedDict
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

#: Where ``npm run build`` writes the app (web/vite.config.ts).
STATIC: Final = Path(__file__).with_name("static")


class Basemap(TypedDict):
    id: str
    name: str
    url: str  # an XYZ tile template: {z}, {x}, {y}
    attribution: str
    max_zoom: int  # the deepest level it has
    #: Whether missions may take their orthophoto from it, once an administrator accepted
    #: the app's warning (georeg.coordinator.basemap_reference; Lior, 22 Dec 2026).
    reference: bool


#: The online basemaps the map offers, the first by default. Public tile services with
#: their own terms of use (attribution shown on the map); for development and trials.
BASEMAPS: Final[tuple[Basemap, ...]] = (
    {"id": "satellite", "name": "Satellite",
     "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer"
            "/tile/{z}/{y}/{x}",
     "attribution": "Imagery © Esri, Maxar, Earthstar Geographics", "max_zoom": 19,
     "reference": True},
    {"id": "streets", "name": "Streets",
     "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
     "attribution": "© OpenStreetMap contributors", "max_zoom": 19, "reference": False},
)  # fmt: skip


def csp(basemaps: tuple[Basemap, ...] = ()) -> str:
    """The pages' policy: this server's own files, and the basemaps' tile servers."""
    tiles = sorted({"https://" + str(urlsplit(b["url"]).hostname) for b in basemaps})
    img = " ".join(["'self'", "blob:", "data:", *tiles])
    return (
        f"default-src 'self'; script-src 'self'; style-src 'self'; img-src {img}; "
        "font-src 'self'; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )


_NOT_BUILT: Final = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>georeg</title></head>
<body><h1>The web app is not built</h1>
<p>Build it with <code>npm ci &amp;&amp; npm run build</code> in the <code>web</code> folder,
then restart the coordinator.</p></body></html>"""


class _Secured:
    """Adds the security headers to every response of the wrapped app. A plain ASGI
    layer, as the API's own (georeg.coordinator.api)."""

    def __init__(self, app: ASGIApp, policy: str, referrer: bytes = b"no-referrer") -> None:
        self.app = app
        self.headers = [
            (b"content-security-policy", policy.encode()),
            (b"x-content-type-options", b"nosniff"),
            (b"referrer-policy", referrer),
        ]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def headed(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), *self.headers]
            await send(message)

        await self.app(scope, receive, headed)


def mount_web(
    app: FastAPI, folder: Path = STATIC, *, basemaps: bool = True, marking: str | None = None
) -> None:
    """Serve the built app in ``folder`` under ``/app/``, and lead ``/`` there; the map
    offers the online :data:`BASEMAPS` unless ``basemaps`` is false."""
    offered = BASEMAPS if basemaps else ()

    @app.get("/web-config", include_in_schema=False)
    def config() -> dict[str, Any]:
        # marking: the restricted mode's classification, for a banner on every page
        return {"basemaps": list(offered), "marking": marking}

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/app/", status_code=307)

    if (folder / "index.html").is_file():
        files: ASGIApp = StaticFiles(directory=folder, html=True)
    else:
        files = HTMLResponse(_NOT_BUILT, status_code=503)
    # With basemaps, the origin only, which tile services ask for (OpenStreetMap refuses
    # none); without, nothing.
    referrer = b"strict-origin" if offered else b"no-referrer"
    app.mount("/app", _Secured(files, csp(offered), referrer), name="app")
