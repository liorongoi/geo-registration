"""The Windows MSI's set-up step (georeg.deploy.windows), on any system: the commands it
would run are recorded, not run."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import pytest

from georeg.cli import build_parser
from georeg.deploy.windows import (
    COORDINATOR,
    DEFAULT_ACCOUNT,
    WORKER,
    Layout,
    Options,
    _quote,
    read_password,
    setup,
)

ACCOUNT = r"EXAMPLE\svc-georeg"


@pytest.fixture
def layout(tmp_path: Path) -> Layout:
    return Layout(tmp_path / "Program Files" / "georeg", tmp_path / "ProgramData" / "georeg")


class Recorder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> None:
        self.calls.append(list(argv))


def _refuse(account: str) -> None:
    raise AssertionError(f"{account} needs no grant")


def _root(xml: Path) -> ET.Element:
    return ET.parse(xml).getroot()  # noqa: S314 (a file this test wrote)


def _arguments(xml: Path) -> str:
    text = _root(xml).findtext("arguments")
    assert text is not None
    return text


def test_a_coordinator_gets_a_database_a_password_and_its_service(layout: Layout) -> None:
    run, granted = Recorder(), list[str]()
    roots = (r"work=\\server\share\work", "dem=D:\\height data")
    (xml,) = setup(layout, Options(account=ACCOUNT, roots=roots), run, granted.append)
    assert xml == layout.services / f"{COORDINATOR}.xml"
    assert granted == [ACCOUNT]  # the AD account may log on as a service
    password = read_password(layout.password_file)
    assert len(password) >= 40
    initdb = next(c for c in run.calls if c[0].endswith("initdb.exe"))
    assert f"--pwfile={layout.password_file}" in initdb
    assert "--auth=scram-sha-256" in initdb
    assert all(password not in " ".join(c) for c in run.calls)  # never on a command line
    acl = {c[1]: c for c in run.calls if c[0] == "icacls"}
    assert f"{ACCOUNT}:(OI)(CI)RX" in acl[str(layout.password_file.parent)]
    assert f"{ACCOUNT}:(OI)(CI)M" in acl[str(layout.pgdata)]
    assert all("/inheritance:r" in c for c in acl.values())

    root = _root(xml)
    assert root.findtext("id") == COORDINATOR
    assert root.findtext("depend") == "georeg-postgres"
    assert root.findtext("executable") == str(layout.python)
    args = _arguments(xml)
    assert args.startswith("-I -m georeg.cli serve --host 127.0.0.1 --port 8000 --workers auto")
    assert "--dsn georeg@127.0.0.1:55433/postgres" in args
    assert '--root "dem=D:\\height data"' in args
    assert r"--root work=\\server\share\work" in args
    assert root.find("serviceaccount") is None  # set by the MSI, with its password
    assert password not in xml.read_text(encoding="utf-8")
    weights = root.find("env[@name='GEOREG_WEIGHTS']")
    assert weights is not None
    assert weights.get("value") == str(layout.home / "weights")


def test_running_it_again_keeps_the_database_and_its_password(layout: Layout) -> None:
    setup(layout, Options(), Recorder(), _refuse)  # Network Service needs no grant
    first = read_password(layout.password_file)
    (layout.pgdata / "PG_VERSION").parent.mkdir(parents=True, exist_ok=True)
    (layout.pgdata / "PG_VERSION").write_text("16\n")
    run = Recorder()
    setup(layout, Options(port=8080, basemap=False), run, _refuse)
    assert read_password(layout.password_file) == first
    assert not any(c[0].endswith("initdb.exe") for c in run.calls)
    assert "*S-1-5-20:(OI)(CI)M" in run.calls[-1]  # Network Service, by its SID
    args = _arguments(layout.services / f"{COORDINATOR}.xml")
    assert "--port 8080" in args
    assert "--no-basemap" in args


def test_a_worker_uses_the_coordinators_database(layout: Layout) -> None:
    options = Options(role="worker", dsn="georeg@coord.example:55433/postgres",
                      account=ACCOUNT)  # fmt: skip
    with pytest.raises(ValueError, match="copy the coordinator's"):
        setup(layout, options, Recorder(), lambda _: None)
    layout.password_file.parent.mkdir(parents=True)
    layout.password_file.write_text("s3cret\n")
    run = Recorder()
    (xml,) = setup(layout, options, run, lambda _: None)
    assert xml.name == f"{WORKER}.xml"
    args = _arguments(xml)
    assert args.startswith("-I -m georeg.cli worker --dsn georeg@coord.example:55433/postgres")
    assert _root(xml).find("depend") is None
    assert not any(c[0].endswith("initdb.exe") for c in run.calls)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"role": "router"}, "role"),
        ({"role": "worker"}, "--dsn"),
        ({"roots": ("work",)}, "NAME=FOLDER"),
        ({"port": 0}, "ports"),
    ],
)
def test_bad_choices_are_refused(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Options(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("arg", "quoted"),
    [
        ("plain", "plain"),
        ("with space", '"with space"'),
        (r"C:\a b\\", r'"C:\a b\\\\"'),
        ('say "hi"', r'"say \"hi\""'),
        ("", '""'),
    ],
)
def test_arguments_are_quoted_for_windows(arg: str, quoted: str) -> None:
    assert _quote(arg) == quoted


def test_an_empty_password_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "db.txt").write_text("\n")
    with pytest.raises(ValueError, match="no password"):
        read_password(tmp_path / "db.txt")


def test_the_cli_reads_the_password_file() -> None:
    args = build_parser().parse_args(["worker", "--dsn", "u@h:1/d", "--password-file", "p"])
    assert args.password_file == Path("p")
    setup_args = build_parser().parse_args(
        ["setup-windows", "--home", "h", "--data", "d", "--roots", "a=x; b=y"]
    )
    assert setup_args.account == DEFAULT_ACCOUNT
