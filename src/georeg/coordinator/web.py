"""The web app's files, served by the coordinator (plan, Phase 3).

The app is built from ``web/`` (``npm run build``) into this package's ``static`` folder,
which the wheel carries; a source checkout that has not built it serves a page saying so.
The app is served under ``/app/`` and ``/`` leads there; the API keeps its own paths.

Every file goes out with a Content-Security-Policy that allows only this server's own
scripts, styles, images and connections: the app loads nothing from the internet (no
online basemaps, no web fonts), and a page from elsewhere cannot frame it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

#: Where ``npm run build`` writes the app (web/vite.config.ts).
STATIC: Final = Path(__file__).with_name("static")

CSP: Final = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
    "font-src 'self'; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
_HEADERS: Final = [
    (b"content-security-policy", CSP.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
]

_NOT_BUILT: Final = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>georeg</title></head>
<body><h1>The web app is not built</h1>
<p>Build it with <code>npm ci &amp;&amp; npm run build</code> in the <code>web</code> folder,
then restart the coordinator.</p></body></html>"""


class _Secured:
    """Adds the security headers to every response of the wrapped app. A plain ASGI
    layer, as the API's own (georeg.coordinator.api)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def headed(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), *_HEADERS]
            await send(message)

        await self.app(scope, receive, headed)


def mount_web(app: FastAPI, folder: Path = STATIC) -> None:
    """Serve the built app in ``folder`` under ``/app/``, and lead ``/`` there."""

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/app/", status_code=307)

    if (folder / "index.html").is_file():
        files: ASGIApp = StaticFiles(directory=folder, html=True)
    else:
        files = HTMLResponse(_NOT_BUILT, status_code=503)
    app.mount("/app", _Secured(files), name="app")
