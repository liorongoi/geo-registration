"""Workers on sites without shared storage (plan, Phase 5, PR 4): the coordinator serves
the files of its jobs over gRPC, a worker keeps inputs in a size-limited LRU cache and
works on a copy of its job's files."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from tests.unit.test_mission import EO_ONLY, _submit, _test_layout, roots, share

from georeg.audit import MemoryAuditLog, NullAuditLog
from georeg.jobs import JobSpec, JobState, MemoryOrchestrator, Resource, Worker
from georeg.jobs.cache import FetchedRoots, FileCache, _companions
from georeg.jobs.model import ImageSpec, StageSpec
from georeg.jobs.orchestrator import LeaseLostError
from georeg.jobs.registration import MissionTasks
from georeg.jobs.remote import RemoteError, RemoteQueue, WorkerService, serve_workers
from georeg.jobs.storage import StorageError, StorageRoots
from georeg.jobs.transfer import FileInfo

__all__ = ["_test_layout", "roots", "share"]  # fixtures, from the mission tests

CPU = Resource.CPU


class _Coordinator:
    """A queue and its gRPC service with ``roots``; a token is its machine's name."""

    def __init__(self, roots: StorageRoots | None) -> None:
        self.queue = MemoryOrchestrator()
        service = WorkerService(self.queue, lambda token: token, NullAuditLog(), roots=roots)
        self.server, port = serve_workers(service, "127.0.0.1:0", threads=16)
        self.url = f"http://127.0.0.1:{port}"
        self.clients: list[RemoteQueue] = []

    def client(self, machine: str) -> RemoteQueue:
        self.clients.append(RemoteQueue(self.url, machine))
        return self.clients[-1]

    def close(self) -> None:
        for c in self.clients:
            c.close()
        self.server.stop(None)


@pytest.fixture
def coordinator(roots: StorageRoots) -> Iterator[_Coordinator]:
    c = _Coordinator(roots)
    yield c
    c.close()


def test_a_mission_runs_on_machines_with_no_shared_storage(
    coordinator: _Coordinator, roots: StorageRoots, tmp_path: Path
) -> None:
    """The Phase 5 gate with no shared root: tile batches on three machines that see only
    the coordinator give the result of one register task on the share; the outputs land
    in the share, and the job's work folder is gone from it."""
    q = coordinator.queue
    whole = _submit(q, roots, images=EO_ONLY)
    _run_local(q, roots, whole)
    split = _submit(q, roots, images=EO_ONLY, match_batches=3)
    machines = []
    for i in range(3):
        remote = coordinator.client(f"m{i}")
        fetched = FetchedRoots(remote, FileCache(tmp_path / f"cache{i}", 1 << 30))
        tasks = MissionTasks(remote, fetched, MemoryAuditLog())
        machines.append(Worker(remote, f"m{i}/cpu", CPU, tasks.handlers()))
    ran = []
    while took := [w.name for w in machines if w.run_once()]:
        ran += took
    for w in machines:
        w.close()
    assert q.status(split).state is JobState.DONE, q.status(split).events
    assert len(set(ran)) == 3
    out = roots.resolve("outputs:runs")
    qa = {j: json.loads((out / j / "eo" / "eo_qa.json").read_text()) for j in (whole, split)}
    for key in ("bias", "tie_points", "grade", "ce90_m"):
        assert qa[split][key] == qa[whole][key]
    assert qa[split]["rpc_out"]["rpb"]["path"] == f"outputs:runs/{split}/eo/eo.RPB"
    assert sorted(p.name for p in (out / split / "eo").iterdir()) == sorted(
        p.name for p in (out / whole / "eo").iterdir()
    )
    assert sorted(p.name for p in (out / split).iterdir()) == ["eo"]  # no work folder left
    # Each machine cached the inputs it read (the image, the orthophoto, the heights).
    cached = {p.name for p in (tmp_path / "cache0" / "files").rglob("*") if p.is_file()}
    assert {"eo.tif", "ortho.tif"} <= cached
    assert not any((tmp_path / "cache0" / "tasks").iterdir())  # task folders emptied


def test_a_joint_mission_runs_on_machines_with_no_shared_storage(
    coordinator: _Coordinator, roots: StorageRoots, tmp_path: Path
) -> None:
    """Two images adjusted together, on two machines that see only the coordinator: each
    reads the other's part of the block from the job's folder, as on the share."""
    q = coordinator.queue
    shared = _submit(q, roots, adjustment=None)
    _run_local(q, roots, shared)
    apart = _submit(q, roots, adjustment=None)
    machines = []
    for i in range(2):
        remote = coordinator.client(f"j{i}")
        fetched = FetchedRoots(remote, FileCache(tmp_path / f"cache{i}", 1 << 30))
        machines.append(Worker(remote, f"j{i}/cpu", CPU, MissionTasks(remote, fetched).handlers()))
    while any([w.run_once() for w in machines]):  # noqa: C419 (every machine, each turn)
        pass
    for w in machines:
        w.close()
    assert q.status(apart).state is JobState.DONE, q.status(apart).events
    out = roots.resolve("outputs:runs")
    for name in ("eo", "side"):
        qa = {j: json.loads((out / j / name / f"{name}_qa.json").read_text())
              for j in (shared, apart)}  # fmt: skip
        assert qa[apart]["adjustment"] == qa[shared]["adjustment"]
        assert qa[apart]["bias"] == qa[shared]["bias"]
    files = {j: sorted(p.relative_to(out / j).as_posix() for p in (out / j).rglob("*"))
             for j in (shared, apart)}  # fmt: skip
    assert files[apart] == files[shared]  # the same files (the block's cache stays in both)


def _run_local(q: MemoryOrchestrator, roots: StorageRoots, job_id: str) -> None:
    tasks = MissionTasks(q, roots)
    w = Worker(q, "here/cpu", CPU, tasks.handlers())
    while q.status(job_id).state is not JobState.DONE and w.run_once():
        pass
    w.close()


# ----------------------------------------------------------------------- the service


def _hold(
    c: _Coordinator, roots: StorageRoots, machine: str = "a", **kw: Any
) -> tuple[RemoteQueue, str]:
    """A mission job (``kw`` as the mission's) of which machine ``machine``'s worker holds
    a task."""
    job_id = _submit(c.queue, roots, **({"images": EO_ONLY} | kw))
    remote = c.client(machine)
    assert remote.claim(f"{machine}/cpu", CPU) is not None
    return remote, job_id


def test_a_worker_reads_inputs_and_its_jobs_files_only(
    coordinator: _Coordinator, roots: StorageRoots, tmp_path: Path
) -> None:
    remote, job_id = _hold(coordinator, roots)
    other = _submit(coordinator.queue, roots, images=EO_ONLY)
    mine, theirs = f"outputs:runs/{job_id}", f"outputs:runs/{other}"
    (roots.resolve(theirs)).mkdir(parents=True)
    (roots.resolve(f"{theirs}/secret.txt")).write_text("theirs")
    info = remote.stat(job_id, "inputs:eo.tif")
    assert info is not None
    assert info.size == roots.resolve("inputs:eo.tif").stat().st_size
    assert remote.stat(job_id, "inputs:missing.tif") is None
    remote.fetch(job_id, "inputs:eo.tif", tmp_path / "eo.tif")
    assert (tmp_path / "eo.tif").read_bytes() == roots.resolve("inputs:eo.tif").read_bytes()
    # Its own folder: written whole, listed, removed (and the folders left empty with it).
    (tmp_path / "r.json").write_text("{}")
    written = remote.upload(job_id, f"{mine}/.work/eo/r.json", tmp_path / "r.json")
    assert (written.path, written.size) == (f"{mine}/.work/eo/r.json", 2)
    assert remote.listing(job_id, mine) == [written]
    remote.remove(job_id, written.path)
    assert not roots.resolve(f"{mine}/.work").exists()
    assert roots.resolve(mine).is_dir()
    # Never another job's outputs, nor a write outside its folder.
    (roots.folder("inputs") / "elsewhere").mkdir()
    (roots.folder("inputs") / "elsewhere" / "x.txt").write_text("not the mission's")
    for call in (lambda: remote.stat(job_id, f"{theirs}/secret.txt"),
                 lambda: remote.stat(job_id, "inputs:elsewhere/x.txt"),
                 lambda: remote.fetch(job_id, f"{theirs}/secret.txt", tmp_path / "x"),
                 lambda: remote.upload(job_id, "inputs:eo.tif", tmp_path / "r.json"),
                 lambda: remote.upload(job_id, mine, tmp_path / "r.json"),
                 lambda: remote.remove(job_id, f"{theirs}/secret.txt")):  # fmt: skip
        with pytest.raises(RemoteError, match="not job"):
            call()
    with pytest.raises(RemoteError, match="job's folder only"):
        remote.listing(job_id, "inputs:eo.tif")
    # Where a link leads out of its root, nothing is served.
    (roots.folder("inputs") / "link.txt").symlink_to(roots.resolve(f"{theirs}/secret.txt"))
    assert remote.stat(job_id, "inputs:link.txt") is None
    with pytest.raises(FileNotFoundError):
        remote.fetch(job_id, "inputs:link.txt", tmp_path / "x")
    assert roots.resolve(f"{theirs}/secret.txt").read_text() == "theirs"
    assert roots.resolve("inputs:eo.tif").read_bytes() == (tmp_path / "eo.tif").read_bytes()
    # The siblings of a file in the output folder leave out other jobs'.
    assert [s.path for s in remote.siblings(job_id, mine)] == []
    with pytest.raises(ValueError, match=r"'\.\.'"):
        remote.stat(job_id, "inputs:../outputs/x")
    with pytest.raises(FileNotFoundError):
        remote.fetch(job_id, "inputs:none.tif", tmp_path / "none")


def test_files_need_a_held_task_of_a_mission_and_roots(
    coordinator: _Coordinator, roots: StorageRoots, tmp_path: Path
) -> None:
    remote, _ = _hold(coordinator, roots)
    with pytest.raises(LeaseLostError):
        remote.stat("another-job", "inputs:eo.tif")  # it holds none of that job's tasks
    plain = coordinator.queue.submit(JobSpec("ana", (ImageSpec("x", (StageSpec("s", CPU),)),)))
    held = coordinator.client("b")
    while (lease := held.claim("b/cpu", CPU)) is not None and lease.job_id != plain:
        pass
    with pytest.raises(RemoteError, match="has no files"):
        held.stat(plain, "inputs:eo.tif")
    bare = _Coordinator(None)
    try:
        _, j = _hold(bare, roots)
        with pytest.raises(RemoteError, match="serves no files"):
            bare.clients[0].stat(j, "inputs:eo.tif")
    finally:
        bare.close()


# -------------------------------------------------------------------------- the cache


def _get(cache: FileCache, name: str, data: bytes, fetched: list[str], mtime: int = 1) -> Path:
    """``name``'s file from a source that holds ``data``, written as a fetch writes it."""

    def fetch(dest: Path) -> None:
        fetched.append(name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        os.utime(dest, ns=(mtime, mtime))

    return cache.get(FileInfo(f"inputs:{name}", len(data), mtime), fetch)


def test_the_cache_keeps_current_files_and_evicts_the_least_recently_used(
    tmp_path: Path,
) -> None:
    cache = FileCache(tmp_path / "c", limit_bytes=10)
    fetched: list[str] = []
    a = _get(cache, "a", b"aaaa", fetched)
    cache.unpin("inputs:a")
    _get(cache, "a", b"aaaa", fetched)
    cache.unpin("inputs:a")
    assert fetched == ["a"]
    assert a.read_bytes() == b"aaaa"
    _get(cache, "a", b"AAAA", fetched, mtime=2)  # changed at the source
    cache.unpin("inputs:a")
    assert fetched == ["a", "a"]
    assert a.read_bytes() == b"AAAA"
    _get(cache, "b", b"bbbb", fetched)
    # b stays pinned (in use); a was used longest ago: it goes to make room for c.
    c = _get(cache, "c", b"cccc", fetched)
    assert not a.exists()
    assert c.exists()
    assert cache.size == 8
    # Past the limit with every file in use: kept all the same.
    _get(cache, "d", b"dddd", fetched)
    assert cache.size == 12
    cache.close()
    # Reopened: what is indexed and on disk stays; a stray part file goes.
    (tmp_path / "c" / "files" / "inputs" / ".x.part").write_bytes(b"?")
    os.utime(c, ns=(5 * 10**9, 5 * 10**9))  # changed behind its back (in whole seconds, as
    # every disk keeps them): forgotten
    again = FileCache(tmp_path / "c", limit_bytes=10)
    assert sorted(p.name for p in (tmp_path / "c" / "files" / "inputs").iterdir()) == ["b", "d"]
    assert again.size == 8
    with pytest.raises(ValueError, match="some bytes"):
        FileCache(tmp_path / "d", 0)


def test_an_input_comes_with_its_companions_and_a_vrt_with_its_sources(
    coordinator: _Coordinator, roots: StorageRoots, tmp_path: Path
) -> None:
    inputs = roots.folder("inputs")
    (inputs / "tiles").mkdir()
    (inputs / "tiles" / "t1.tif").write_bytes(b"1" * 10)
    (inputs / "big").mkdir()
    (inputs / "big" / "scene.ntf").write_bytes(b"s" * 2_000_000)
    (inputs / "big" / "scene_rpc_org.txt").write_bytes(b"r" * 2_000_000)  # named after it
    (inputs / "big" / "other.ntf").write_bytes(b"o" * 2_000_000)  # neither: left
    (inputs / "big" / "LICENCE.json").write_text("{}")  # small: comes
    (inputs / "dem.vrt").write_text(
        '<VRTDataset><VRTRasterBand><SimpleSource><SourceFilename relativeToVRT="1">'
        "tiles/t1.tif</SourceFilename></SimpleSource><SimpleSource>"
        '<SourceFilename relativeToVRT="1">../../etc/passwd</SourceFilename></SimpleSource>'
        "</VRTRasterBand></VRTDataset>"
    )
    remote, job_id = _hold(coordinator, roots, dem=["inputs:dem.vrt"],
                           images=[{"path": "inputs:eo.tif"},
                                   {"path": "inputs:big/scene.ntf", "name": "scene"}])  # fmt: skip
    fetched = FetchedRoots(remote, FileCache(tmp_path / "cache", 1 << 30))
    assert fetched.resolve("inputs:dem.vrt") == tmp_path / "cache" / "files" / "inputs" / "dem.vrt"
    with fetched.task(job_id, f"outputs:runs/{job_id}"):
        dem = fetched.resolve("inputs:dem.vrt")
        assert dem.read_text().startswith("<VRTDataset>")
        assert (dem.parent / "tiles" / "t1.tif").read_bytes() == b"1" * 10
        scene = fetched.resolve("inputs:big/scene.ntf")
        names = sorted(p.name for p in scene.parent.iterdir())
        assert names == ["LICENCE.json", "scene.ntf", "scene_rpc_org.txt"]
        assert scene.stat().st_mtime_ns == (inputs / "big" / "scene.ntf").stat().st_mtime_ns
        assert fetched.store(scene) == "inputs:big/scene.ntf"
        out = fetched.resolve(f"outputs:runs/{job_id}/eo/x.txt")
        assert fetched.store(out) == f"outputs:runs/{job_id}/eo/x.txt"
        with pytest.raises(StorageError, match="other jobs' folders"):
            fetched.resolve("outputs:runs")
    assert fetched.names == ("inputs",)
    with pytest.raises(StorageError):
        fetched.folder("Bad")
    with pytest.raises(StorageError, match="under no storage root"):
        fetched.store(tmp_path)


def test_a_task_sends_back_what_it_changed_only_when_it_succeeds(
    coordinator: _Coordinator, roots: StorageRoots, tmp_path: Path
) -> None:
    remote, job_id = _hold(coordinator, roots)
    job = f"outputs:runs/{job_id}"
    for rel, text in ((".work/eo/a.txt", "a"), (".work/eo/b.txt", "b"), ("eo/kept.txt", "k")):
        p = roots.resolve(f"{job}/{rel}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    fetched = FetchedRoots(remote, FileCache(tmp_path / "cache", 1 << 30))

    def fails() -> None:
        with fetched.task(job_id, job, [".work/eo"]):
            work = fetched.resolve(f"{job}/.work/eo")
            assert sorted(p.name for p in work.iterdir()) == ["a.txt", "b.txt"]
            (work / "a.txt").unlink()
            raise RuntimeError("the task failed")

    with pytest.raises(RuntimeError):
        fails()
    assert roots.resolve(f"{job}/.work/eo/a.txt").exists()  # nothing sent back
    with fetched.task(job_id, job, [".work/eo", "eo"]):
        work = fetched.resolve(f"{job}/.work/eo")
        (work / "a.txt").unlink()
        (work / "b.txt").write_text("b2")
        (fetched.resolve(f"{job}/eo") / "new.txt").write_text("n")
    assert not roots.resolve(f"{job}/.work/eo/a.txt").exists()
    assert roots.resolve(f"{job}/.work/eo/b.txt").read_text() == "b2"
    assert roots.resolve(f"{job}/eo/new.txt").read_text() == "n"
    assert roots.resolve(f"{job}/eo/kept.txt").read_text() == "k"


def test_the_files_named_after_an_input_come_first_and_other_images_stay() -> None:
    def f(name: str, size: int = 1000) -> FileInfo:
        return FileInfo(f"inputs:s/{name}", size, 1)

    siblings = [f(f"s{i:03}.RPB") for i in range(1, 101)] + [
        f("s100.tif", 5 << 30), f("s100_ms.tif", 20 << 30), f("s100.tif.aux.xml"),
        f("s100_rpc_org.txt"), f("IMG.PHR.R1C1.tif", 5 << 30), f("IMG.PHR.R1C1.RPB"),
        f("IMG.PHR.R1C2.tif", 5 << 30), f("IMG.PHR.R1C2.RPB"),
    ]  # fmt: skip
    got = [s.path.rpartition("/")[2] for s in _companions("inputs:s/s100.tif", siblings)]
    assert got[:3] == ["s100.RPB", "s100.tif.aux.xml", "s100_rpc_org.txt"]  # its own first
    assert "s100_ms.tif" not in got  # named after it, but another image
    assert len(got) == 3 + 64  # then 64 small others
    dotted = [s.path.rpartition("/")[2] for s in _companions("inputs:s/IMG.PHR.R1C1.tif", siblings)]
    assert dotted[:1] == ["IMG.PHR.R1C1.RPB"]
    assert "IMG.PHR.R1C2.tif" not in dotted


def test_a_file_sent_at_once_is_seen_by_another_task_and_not_sent_again(
    coordinator: _Coordinator, roots: StorageRoots, tmp_path: Path
) -> None:
    remote, job_id = _hold(coordinator, roots)
    job = f"outputs:runs/{job_id}"
    uploads: list[str] = []
    real = remote.upload

    def upload(j: str, path: str, src: Path) -> FileInfo:
        uploads.append(path)
        return real(j, path, src)

    remote.upload = upload  # type: ignore[method-assign]
    one = FetchedRoots(remote, FileCache(tmp_path / "one", 1 << 30))
    two = FetchedRoots(remote, FileCache(tmp_path / "two", 1 << 30))
    with one.task(job_id, job, ["eo"]):
        qa = one.resolve(f"{job}/eo/eo_qa.json")
        qa.parent.mkdir(parents=True)
        qa.write_text("{}")
        assert one.exists(f"{job}/eo/eo_qa.json")  # its own, not yet sent
        with two.task(job_id, job):
            assert not two.exists(f"{job}/eo/eo_qa.json")
            one.send(qa)
            assert two.exists(f"{job}/eo/eo_qa.json")
    assert uploads == [f"{job}/eo/eo_qa.json"]  # once
    with pytest.raises(StorageError, match="only while a task runs"):
        one.exists(f"{job}/eo/eo_qa.json")
    with pytest.raises(StorageError, match="no file of a running task"):
        one.send(qa)
