from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from georeg.geometry.synthetic import open_rpc_image, scene_model
from georeg.jobs.mission import Licence, Mission
from georeg.jobs.storage import StorageRoots
from georeg.watch import (
    MAX_FOLDERS,
    MemoryWatchStore,
    WatchFolderIn,
    WatchService,
    new_folder,
    notices,
)

PROFILE: dict[str, Any] = {"ortho": "data:ortho.tif", "dem": ["data:dem.tif"],
                           "output": "out:watch", "vendor_ce90_m": 5.0}  # fmt: skip


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _image(path: Path, seed: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.random.default_rng(seed).integers(0, 255, (1, 32, 32), dtype=np.uint8)
    open_rpc_image(path, scene_model(), data).close()
    return path


class Harness:
    def __init__(self, tmp_path: Path, mode: str = "automatic", fail: str | None = None) -> None:
        self.base = tmp_path / "share"
        (self.base / "incoming").mkdir(parents=True)
        self.roots = StorageRoots({"data": self.base, "out": tmp_path / "out"})
        self.store = MemoryWatchStore()
        self.clock = Clock()
        self.submitted: list[Mission] = []
        self.audit: list[tuple[str, str]] = []
        self.fail = fail

        def submit(m: Mission) -> str:
            if self.fail:
                raise ValueError(self.fail)
            self.submitted.append(m)
            return f"job{len(self.submitted)}"

        def record(actor: str, action: str, **_: object) -> None:
            self.audit.append((actor, action))

        self.ended: dict[str, str] = {}
        self.service = WatchService(self.store, self.roots, submit, record,
                                    job_state=self.ended.get, wall=self.clock)  # fmt: skip
        spec = WatchFolderIn(name="Deliveries", folder="data:incoming", mode=mode,  # type: ignore[arg-type]
                             interval_s=60, profile=PROFILE)  # fmt: skip
        self.folder = new_folder(spec, "dana", self.clock())
        self.store.add_folder(self.folder)

    def scan(self) -> list[Any]:
        self.clock.t += 60
        folder = self.store.folder(self.folder.id)
        assert folder is not None
        return self.service.scan(folder)


def test_a_delivery_is_taken_once_it_stops_changing(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    _image(h.base / "incoming" / "order1" / "IMG_01.tif")
    assert h.scan() == []  # first seen: wait a scan
    taken = h.scan()
    assert [p.path for p in taken] == ["data:incoming/order1/IMG_01.tif"]
    assert taken[0].state == "submitted"
    assert taken[0].job_id == "job1"
    [mission] = h.submitted
    assert mission.owner == "dana"
    assert [i.path for i in mission.images] == ["data:incoming/order1/IMG_01.tif"]
    assert mission.ortho == "data:ortho.tif"
    assert h.scan() == []  # taken once
    assert ("dana", "watch.submit") in h.audit
    folder = h.store.folder(h.folder.id)
    assert folder is not None
    assert folder.files == 1
    assert folder.scanned_at == h.clock()


def test_a_folders_licence_tags_its_images(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    tag = Licence(provider="Example Imaging", order_id="PO-7")
    folder = replace(h.folder, spec=h.folder.spec.model_copy(update={"licence": tag}))
    h.store.change_folder(folder)
    _image(h.base / "incoming" / "a.tif")
    h.scan()
    h.scan()
    [mission] = h.submitted
    assert mission.images[0].licence == tag


def test_a_folder_still_growing_waits(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    img = _image(h.base / "incoming" / "a.tif")
    h.scan()
    with img.open("ab") as f:  # still being copied
        f.write(b"\0" * 10)
    assert h.scan() == []
    (h.base / "incoming" / "a.rpb.part").write_text("x")  # a sibling still arriving
    assert h.scan() == []
    assert len(h.scan()) == 1


def test_an_image_without_rpc_is_not_a_product(tmp_path: Path) -> None:
    import rasterio  # noqa: PLC0415

    h = Harness(tmp_path)
    thumb = h.base / "incoming" / "browse.tif"
    from rasterio.transform import from_origin  # noqa: PLC0415

    with rasterio.open(thumb, "w", driver="GTiff", width=4, height=4, count=1, dtype="uint8",
                       crs="EPSG:4326", transform=from_origin(34, 32, 1, 1)) as dst:  # fmt: skip
        dst.write(np.zeros((1, 4, 4), np.uint8))
    h.scan()
    assert h.scan() == []
    assert h.store.products(h.folder.id) == []
    # The RPC arrives later as a sidecar copy of a real image's: the folder changed, so the
    # image is looked at again (here it is replaced by one with an RPC).
    _image(thumb)
    h.scan()
    assert len(h.scan()) == 1


def test_redelivery_is_logged_not_taken(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    img = _image(h.base / "incoming" / "a" / "x.tif", seed=3)
    h.scan()
    h.scan()
    copy = h.base / "incoming" / "b" / "x.tif"
    copy.parent.mkdir()
    copy.write_bytes(img.read_bytes())
    h.scan()
    [dup] = h.scan()
    assert dup.state == "duplicate"
    assert dup.duplicate_of == h.store.products(h.folder.id)[-1].id
    assert len(h.submitted) == 1
    assert ("dana", "watch.duplicate") in h.audit


def test_manual_mode_waits_ready(tmp_path: Path) -> None:
    h = Harness(tmp_path, mode="manual")
    _image(h.base / "incoming" / "a.tif")
    h.scan()
    [p] = h.scan()
    assert p.state == "ready"
    assert h.submitted == []
    area = {"areas": [{"name": "site", "geometry": {"type": "Polygon", "coordinates": [
        [[34.0, 31.0], [34.1, 31.0], [34.1, 31.1], [34.0, 31.0]]]}}]}  # fmt: skip
    folder = h.store.folder(h.folder.id)
    assert folder is not None
    done = h.service.send(folder, p, aoi=area, by="erin")
    assert done.state == "submitted"
    [mission] = h.submitted
    assert mission.aoi is not None
    assert mission.aoi.areas[0].name == "site"
    assert ("erin", "watch.submit") in h.audit


def test_a_refused_submission_is_a_failed_product(tmp_path: Path) -> None:
    h = Harness(tmp_path, fail="data:ortho.tif: no such file")
    _image(h.base / "incoming" / "a.tif")
    h.scan()
    [p] = h.scan()
    assert p.state == "failed"
    assert p.reason == "data:ortho.tif: no such file"
    assert ("dana", "watch.failed") in h.audit


def test_due_follows_state_and_interval(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    assert [f.id for f in h.service.due()] == [h.folder.id]  # never scanned
    assert h.service.tick() == 1
    assert h.service.tick() == 0  # not due again yet
    h.clock.t += 61
    folder = h.store.folder(h.folder.id)
    assert folder is not None
    from dataclasses import replace  # noqa: PLC0415

    h.store.change_folder(replace(folder, state="paused"))
    assert h.service.tick() == 0


def test_a_missing_folder_is_reported(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    (h.base / "incoming").rmdir()
    assert h.scan() == []
    folder = h.store.folder(h.folder.id)
    assert folder is not None
    assert "not a folder" in (folder.error or "")


def test_hidden_files_and_folders_are_left_out(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    _image(h.base / "incoming" / ".partial" / "a.tif")
    _image(h.base / "incoming" / ".b.tif")
    h.scan()
    assert h.scan() == []


def test_notices_tell_the_owner_what_happened(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    _image(h.base / "incoming" / "a.tif")
    h.scan()
    [p] = h.scan()
    h.service.follow()
    assert [n.event for n in notices(h.store, None)] == ["queued", "arrived"]
    h.ended["job1"] = "done"
    h.clock.t += 5
    h.service.follow()
    h.service.follow()  # noted once
    events = notices(h.store, "dana")
    assert [n.event for n in events] == ["finished", "queued", "arrived"]
    assert events[0].detail == {"job_id": "job1", "state": "done"}
    assert events[0].at == h.clock()
    assert notices(h.store, "erin") == []
    assert p.id == events[0].product


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"mode": "automatic"}, "needs a job profile"),
        ({"profile": {**PROFILE, "owner": "x"}}, "does not name owner"),
        ({"profile": {"ortho": None}}, "Field required"),
        ({"interval_s": 5}, "greater than or equal"),
        ({"folder": "data:../x"}, "not allowed"),
        ({"name": "a\nb"}, "pattern"),
    ],
)
def test_folder_spec_is_checked(body: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        WatchFolderIn.model_validate({"name": "a", "folder": "data:in", **body})


def test_store_names_and_limits() -> None:
    store = MemoryWatchStore()
    spec = WatchFolderIn(name="a", folder="data:in")
    store.add_folder(new_folder(spec, "dana", 1.0))
    with pytest.raises(ValueError, match="already have"):
        store.add_folder(new_folder(spec, "dana", 2.0))
    store.add_folder(new_folder(spec, "erin", 2.0))  # names are each owner's own
    for i in range(MAX_FOLDERS - 2):
        store.add_folder(new_folder(WatchFolderIn(name=f"f{i}", folder="data:in"), "d", 3.0))
    with pytest.raises(ValueError, match="at most"):
        store.add_folder(new_folder(WatchFolderIn(name="z", folder="data:in"), "d", 4.0))


def test_removing_a_folder_drops_its_products(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    _image(h.base / "incoming" / "a.tif")
    h.scan()
    [p] = h.scan()
    assert h.store.remove_folder(h.folder.id)
    assert h.store.product(p.id) is None
    assert not h.store.remove_folder(h.folder.id)


def test_poller_thread_starts_and_stops(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.service.start(every_s=0.01)
    h.service.start()  # once only
    for _ in range(200):
        folder = h.store.folder(h.folder.id)
        if folder is not None and folder.scanned_at is not None:
            break
        time.sleep(0.01)
    h.service.stop()
    folder = h.store.folder(h.folder.id)
    assert folder is not None
    assert folder.scanned_at is not None


def test_a_pause_during_a_scan_is_kept_and_stops_it(tmp_path: Path) -> None:
    from dataclasses import replace  # noqa: PLC0415

    h = Harness(tmp_path)
    _image(h.base / "incoming" / "a.tif")
    _image(h.base / "incoming" / "b.tif", seed=1)
    h.scan()
    known = h.store.known

    def pause_then_known(*args: Any) -> set[tuple[str, int, int]]:
        now = h.store.folder(h.folder.id)
        assert now is not None
        h.store.change_folder(replace(now, state="paused"))
        return known(*args)

    h.store.known = pause_then_known  # type: ignore[method-assign]
    assert h.scan() == []
    assert h.submitted == []
    folder = h.store.folder(h.folder.id)
    assert folder is not None
    assert folder.state == "paused"  # the scan's own update did not undo it
    assert folder.scanned_at == h.clock()


def test_a_product_is_never_sent_twice(tmp_path: Path) -> None:
    h = Harness(tmp_path, mode="manual")
    _image(h.base / "incoming" / "a.tif")
    h.scan()
    [p] = h.scan()
    folder = h.store.folder(h.folder.id)
    assert folder is not None
    assert h.service.send(folder, p, aoi=None, by="dana").state == "submitted"
    with pytest.raises(ValueError, match="is submitted"):
        h.service.send(folder, p, aoi=None, by="dana")
    assert len(h.submitted) == 1


def test_follow_notes_ended_jobs(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    _image(h.base / "incoming" / "a.tif")
    h.scan()
    [p] = h.scan()
    h.service.follow()
    assert h.store.following() == [h.store.product(p.id)]
    h.ended[p.job_id] = "done"
    h.service.follow()
    assert h.store.following() == []
    done = h.store.product(p.id)
    assert done is not None
    assert done.job_state == "done"


def test_a_coordinator_that_stops_leading_takes_no_more_files(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    _image(h.base / "incoming" / "a.tif")
    assert h.scan() == []
    h.service._stop.set()  # stepped down mid-round: the next leader takes the file
    assert h.scan() == []
    assert h.submitted == []
    h.service.start(every_s=3600)  # leads again: a fresh start, so it scans again
    assert [p.path for p in h.scan()] == ["data:incoming/a.tif"]
    h.service.stop()
