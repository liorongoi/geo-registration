"""Storage roots picked on one's own PC (georeg.own_folders, POST /storage/pick); the system's
window itself is stood in for (the Windows CI opens the real one)."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from georeg import own_folders
from georeg.audit import MemoryAuditLog
from georeg.cli import main
from georeg.coordinator import api
from georeg.coordinator.auth import LocalAdmin, Sessions
from georeg.coordinator.browse import list_folder
from georeg.coordinator.find_images import find_images
from georeg.jobs import MemoryOrchestrator
from georeg.jobs.storage import StorageError, StorageRoots
from georeg.own_folders import (
    OwnFolders,
    PickBusyError,
    PickError,
    ask_on_screen,
    load_roots,
    save_roots,
)


class Screen:
    """The user at the window: picks ``answer``."""

    def __init__(self, *answer: Path) -> None:
        self.answer, self.asked = list(answer), list[tuple[str, Path | None]]()

    def __call__(self, what: str, start: Path | None) -> list[Path]:
        self.asked.append((what, start))
        return self.answer


@pytest.fixture
def pc(tmp_path: Path) -> Path:
    for folder in ("work/in", "Delivery 7/P001"):
        (tmp_path / folder).mkdir(parents=True)
    save_roots(tmp_path / "desktop.json", {"work": str(tmp_path / "work")})
    return tmp_path


def _own(pc: Path, screen: Screen) -> OwnFolders:
    file = pc / "desktop.json"
    return OwnFolders(StorageRoots(load_roots(file)), file, screen)


def test_a_file_picked_anywhere_brings_its_folder(pc: Path) -> None:
    files = [pc / "Delivery 7" / "P001" / n for n in ("a.tif", "b.tif")]
    screen = Screen(*files, pc / "work" / "in" / "c.tif")
    own = _own(pc, screen)
    assert own.pick("images", "work:in") == ["p001:a.tif", "p001:b.tif", "work:in/c.tif"]
    assert screen.asked == [("images", pc / "work" / "in")]
    assert own.roots.resolve("p001:a.tif") == files[0]
    assert load_roots(pc / "desktop.json") == own.folders() == {
        "work": str(pc / "work"), "p001": str(pc / "Delivery 7" / "P001")}  # fmt: skip


def test_a_folder_is_added_once_and_results_go_inside_it(pc: Path) -> None:
    own = _own(pc, Screen(pc / "Delivery 7"))
    assert own.pick("folder") == ["delivery-7:"]
    assert own.pick("folder", "delivery-7:") == ["delivery-7:"]
    assert own.pick("output", "gone:x") == ["delivery-7:georeg-results"]
    assert (pc / "Delivery 7" / "georeg-results").is_dir()
    own.ask = Screen(pc / "Delivery 7" / "P001")
    assert own.pick("output") == ["delivery-7:P001"]
    assert own.roots.names == ("work", "delivery-7")


def test_a_folder_added_in_georegs_window_meanwhile_is_kept(pc: Path) -> None:
    own = _own(pc, Screen(pc / "Delivery 7"))
    kept = {"work": str(pc / "work"), "delivery-7": str(pc / "elsewhere")}
    save_roots(pc / "desktop.json", kept)
    assert own.pick("folder") == ["delivery-7-2:"]
    assert load_roots(pc / "desktop.json") == {**kept, "delivery-7-2": str(pc / "Delivery 7")}


def test_a_file_georeg_cannot_name_adds_no_folder(pc: Path) -> None:
    own = _own(pc, Screen(pc / "Delivery 7" / "scan:1.tif"))
    with pytest.raises(StorageError):
        own.pick("images")
    assert own.roots.names == ("work",)


def test_a_file_has_one_stored_path_under_overlapping_roots(pc: Path) -> None:
    (pc / "Delivery 7" / "P001" / "a.tif").write_bytes(b"x")
    own = _own(pc, Screen(pc / "Delivery 7" / "P001" / "a.tif"))
    assert own.pick("images") == ["p001:a.tif"]
    own.ask = Screen(pc / "Delivery 7")
    assert own.pick("folder") == ["delivery-7:"]
    [file] = list_folder(own.roots, "delivery-7", "P001")["files"]
    assert file["path"] == "p001:a.tif"
    [image] = find_images(own.roots, "delivery-7")["images"]
    assert (image["path"], image["below"]) == ("p001:a.tif", "P001/a.tif")


def test_only_one_window_opens(pc: Path) -> None:
    opened, close = threading.Event(), threading.Event()

    def slow(_: str, __: Path | None) -> list[Path]:
        opened.set()
        close.wait(10)
        return []

    own = OwnFolders(StorageRoots(), pc / "desktop.json", slow)
    first = threading.Thread(target=own.pick, args=("images",))
    first.start()
    opened.wait(10)
    with pytest.raises(PickBusyError, match="open already"):
        own.pick("images")
    close.set()
    first.join()
    assert own.pick("images") == []  # and it can open again


def test_the_window_is_a_process_that_answers_in_json(monkeypatch: pytest.MonkeyPatch) -> None:
    done = subprocess.CompletedProcess([], 0, '["C:/תמונות/a.tif"]', "")
    calls: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return done

    monkeypatch.setattr(own_folders.subprocess, "run", run)
    assert ask_on_screen("images", None) == [Path("C:/תמונות/a.tif")]
    assert calls[0][-4:] == ["-m", "georeg.own_folders", "images", ""]
    done.returncode, done.stderr = 1, "Traceback\n_tkinter.TclError: no display\n"
    with pytest.raises(PickError, match=r"did not open: _tkinter\.TclError: no display"):
        ask_on_screen("images", None)

    def late(*_: object, **__: object) -> None:
        raise subprocess.TimeoutExpired("python", 1)

    monkeypatch.setattr(own_folders.subprocess, "run", late)
    assert ask_on_screen("images", None) == []


def test_the_window_prints_what_was_picked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(own_folders, "show", lambda what, start: [f"{start}/{what}.tif"])
    assert own_folders.main(["ortho", "/a"]) == 0
    assert json.loads(capsys.readouterr().out) == ["/a/ortho.tif"]
    with pytest.raises(SystemExit, match="cannot pick 'passwords'"):
        own_folders.main(["passwords", ""])


def test_the_page_asks_for_the_window_and_the_log_names_the_new_folder(pc: Path) -> None:
    own, log = _own(pc, Screen(pc / "Delivery 7")), MemoryAuditLog()
    app = api.create_app(MemoryOrchestrator(), own.roots, audit=log, own_folders=own)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    r = client.post("/storage/pick", json={"what": "folder", "start": None})
    assert r.json() == {"paths": ["delivery-7:"], "previews": []}
    assert client.get("/storage").json() == {
        "roots": ["work", "delivery-7"],
        "folders": {"work": str(pc / "work"), "delivery-7": str(pc / "Delivery 7")}}  # fmt: skip
    assert [f["name"] for f in client.get("/storage/delivery-7").json()["folders"]] == ["P001"]
    assert [(e.action, e.subject) for e in log.entries(10)] == [
        ("storage.add", {"root": "delivery-7"})]  # fmt: skip
    (pc / "Delivery 7" / "small.tif").write_bytes(b"x")  # nothing georeg can use
    own.ask = Screen(pc / "Delivery 7" / "small.tif")
    r = client.post("/storage/pick", json={"what": "images"})
    assert r.json() == {"paths": [], "previews": ["delivery-7:small.tif"]}
    cross = client.post("/storage/pick", json={"what": "folder"},
                        headers={"origin": "https://example.com"})  # fmt: skip
    assert cross.status_code == 403
    assert client.post("/storage/pick", json={"what": "anything"}).status_code == 422

    def broken(*_: object) -> list[Path]:
        raise PickError("the window to pick from did not open: no screen")

    own.ask = broken
    refused = client.post("/storage/pick", json={"what": "folder"})
    assert refused.status_code == 422
    assert "no screen" in refused.json()["detail"]
    with own._open:
        assert client.post("/storage/pick", json={"what": "folder"}).status_code == 409


def test_a_sites_server_never_opens_a_window(pc: Path) -> None:
    client = TestClient(api.create_app(MemoryOrchestrator()), base_url="http://127.0.0.1:8000")
    assert client.post("/storage/pick", json={"what": "folder"}).status_code == 404
    access = api.Access(LocalAdmin(None), Sessions())
    with pytest.raises(ValueError, match="own PC"):
        api.create_app(MemoryOrchestrator(), access=access, own_folders=_own(pc, Screen()))


def test_the_option_is_refused_with_sign_in(pc: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (pc / "hash").write_text("x")
    argv = ["serve", "--own-folders", str(pc / "f.json"), "--admin-password-file", str(pc / "hash")]
    assert main(argv) != 0
    assert "--own-folders is for one person's own PC" in capsys.readouterr().err


def test_a_root_is_added_once() -> None:
    roots = StorageRoots({"work": Path("/w").absolute()})
    with pytest.raises(StorageError, match="there already"):
        roots.add("work", Path("/x").absolute())
