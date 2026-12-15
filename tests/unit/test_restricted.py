"""The restricted security mode (SRS NFR-SEC-005): a marking on every output and page,
every data read audited, and no outbound connections."""

from __future__ import annotations

import base64
import http.server
import re
import threading
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from georeg.audit import MemoryAuditLog
from georeg.connectors.http import Connection, ServiceClient
from georeg.connectors.inside import OutsideError, addresses, networks, transport
from georeg.coordinator import api
from georeg.jobs.memory import MemoryOrchestrator

TEN = networks(["10.0.0.0/8"])


def test_only_the_sites_addresses_are_reached() -> None:
    assert addresses("10.1.2.3", TEN) == ["10.1.2.3"]
    assert addresses("wms.site", TEN, lambda h: ["10.0.0.7"]) == ["10.0.0.7"]
    with pytest.raises(OutsideError, match="outside the site's networks"):
        addresses("tiles.example", TEN, lambda h: ["10.0.0.7", "93.184.216.34"])
    with pytest.raises(OutsideError, match="cannot be found"):
        addresses("nowhere.site", TEN, lambda h: [])


def _server() -> tuple[http.server.HTTPServer, str]:
    class Ok(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Ok)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/wms"


def test_a_service_outside_the_site_is_never_reached() -> None:
    srv, url = _server()
    try:
        conn = Connection.model_validate({"url": url})
        with (
            ServiceClient(conn, retries=0, transport=transport(conn, TEN)) as client,
            pytest.raises(OutsideError),
        ):
            client.get(url)
        here = transport(conn, networks(["127.0.0.0/8"]))  # the site's network: reached
        with ServiceClient(conn, retries=0, transport=here) as client:
            assert client.get(url).content == b"ok"
        assert transport(conn, None) is None  # the standard mode: no limit
    finally:
        srv.shutdown()
        srv.server_close()


def _app(restricted: api.Restricted | None) -> tuple[TestClient, MemoryAuditLog]:
    log = MemoryAuditLog()
    app = api.create_app(MemoryOrchestrator(), audit=log, restricted=restricted)
    return TestClient(app, base_url="http://127.0.0.1:8000"), log


def test_the_mode_is_checked() -> None:
    with pytest.raises(ValueError, match="pattern"):
        api.Restricted("two\nlines")
    with pytest.raises(ValueError, match="does not appear to be"):
        api.Restricted("SECRET", ("not-a-network",))


def test_restricted_mode_marks_and_audits() -> None:
    client, log = _app(api.Restricted("TEST MARKING"))
    config = client.get("/web-config").json()
    assert config == {"basemaps": [], "marking": "TEST MARKING"}  # no online basemaps
    assert client.get("/jobs").status_code == 200
    [read] = log.entries(action="data.read")
    assert (read.subject, read.detail["path"]) == ({"route": "jobs"}, "/jobs")
    standard, quiet = _app(None)
    assert standard.get("/web-config").json()["marking"] is None
    assert standard.get("/jobs").status_code == 200
    assert quiet.entries(action="data.read") == []


def pdf_text(data: bytes) -> str:
    """The text a PDF's content streams draw (enough to find a marking)."""
    out = []
    for raw in re.findall(rb"stream\r?\n(.*?)endstream", data, re.S):
        text = raw.strip()
        try:  # ReportLab's: ASCII85, then Flate
            text = zlib.decompress(base64.a85decode(text.removesuffix(b"~>")))
        except (ValueError, zlib.error):
            text = raw
        out.append(text.decode("latin-1"))
    return "\n".join(out)


def pages_marked(path: Path, marking: str) -> tuple[int, int]:
    """How many times ``marking`` is drawn, and how many pages the PDF has."""
    data = path.read_bytes()
    pages = len(re.findall(rb"/Type /Page\b", data))
    return pdf_text(data).count(f"({marking})"), pages
