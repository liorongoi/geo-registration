"""The Windows MSI's set-up step (georeg.deploy.windows), on any system: the commands it
would run are recorded, not run."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from georeg.cli import build_parser
from georeg.deploy.windows import (
    COORDINATOR,
    DEFAULT_ACCOUNT,
    FIREWALL_RULE,
    FORGET,
    WORKER,
    Layout,
    Options,
    check_argv,
    listed,
    setup,
)
from georeg.jobs.postgres import read_password

ACCOUNT = r"EXAMPLE\svc-georeg"


@pytest.fixture
def layout(tmp_path: Path) -> Layout:
    return Layout(tmp_path / "Program Files" / "georeg", tmp_path / "ProgramData" / "georeg")


class Recorder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> None:
        self.calls.append(list(argv))


def _setup(layout: Layout, options: Options, run: Recorder,
           grant: Callable[[str], None]) -> list[Path]:  # fmt: skip
    return setup(layout, options, run, grant, lambda paths, account: [])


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
    (xml,) = _setup(layout, Options(account=ACCOUNT, roots=roots), run, granted.append)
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
    assert f"--secret-key-file {layout.secret_key_file}" in args
    assert len(layout.secret_key_file.read_text().strip()) == 64
    assert '--root "dem=D:\\height data"' in args
    assert r"--root work=\\server\share\work" in args
    assert root.find("serviceaccount") is None  # set by the MSI, with its password
    assert password not in xml.read_text(encoding="utf-8")
    weights = root.find("env[@name='GEOREG_WEIGHTS']")
    assert weights is not None
    assert weights.get("value") == str(layout.home / "weights")


def test_running_it_again_keeps_the_database_and_its_password(layout: Layout) -> None:
    _setup(layout, Options(), Recorder(), _refuse)  # Network Service needs no grant
    first = read_password(layout.password_file)
    key = layout.secret_key_file.read_text()
    (layout.pgdata / "PG_VERSION").parent.mkdir(parents=True, exist_ok=True)
    (layout.pgdata / "PG_VERSION").write_text("16\n")
    run = Recorder()
    _setup(layout, Options(port=8080, basemap=False), run, _refuse)
    assert read_password(layout.password_file) == first
    assert layout.secret_key_file.read_text() == key  # kept: the stored passwords open
    assert not any(c[0].endswith("initdb.exe") for c in run.calls)
    icacls = [c for c in run.calls if c[0] == "icacls"]
    assert "*S-1-5-20:(OI)(CI)M" in icacls[-1]  # Network Service, by its SID
    args = _arguments(layout.services / f"{COORDINATOR}.xml")
    assert "--port 8080" in args
    assert "--no-basemap" in args


AD = {"url": "ldaps://dc.example.test", "domain": "EXAMPLE", "base_dn": "DC=example,DC=test",
      "users_group": "CN=georeg-users,DC=example,DC=test",
      "admins_group": "CN=georeg-admins,DC=example,DC=test"}  # fmt: skip


def test_a_coordinator_behind_the_sites_nginx_signs_users_in(layout: Layout) -> None:
    given = layout.data.parent / "admin-only" / "ad.json"
    given.parent.mkdir(parents=True)
    given.write_bytes(b"\xef\xbb\xbf" + json.dumps(AD).encode())  # as Notepad saves it
    options = Options(ad_config=given, public_hosts=("georeg.example.test",),
                      proxies=("10.0.0.5", "10.1.0.0/24"))  # fmt: skip
    run = Recorder()
    (xml,) = _setup(layout, options, run, _refuse)
    assert json.loads(layout.ad_config.read_text(encoding="utf-8-sig")) == AD
    args = _arguments(xml)
    assert args.startswith("-I -m georeg.cli serve --host 0.0.0.0 --port 8000")
    assert f"--admin-password-file {layout.admin_hash}" in args
    assert f"--ad-config {layout.ad_config}" in args
    assert "--public-host georeg.example.test" in args
    assert "--trusted-proxy 10.0.0.5 --trusted-proxy 10.1.0.0/24" in args
    rule = next(
        c for c in run.calls if c[:5] == ["netsh", "advfirewall", "firewall", "add", "rule"]
    )
    assert "localport=8000" in rule
    assert "remoteip=10.0.0.5,10.1.0.0/24" in rule  # the NGINX servers alone

    run = Recorder()  # again without proxies: this machine only, no rule; AD kept
    args = _arguments(_setup(layout, Options(), run, _refuse)[0])
    assert "--host 127.0.0.1" in args
    assert "--ad-config" in args
    assert not any("add" in c for c in run.calls if c[0] == "netsh")


def test_without_sign_in_the_coordinator_stays_on_this_machine(layout: Layout) -> None:
    with pytest.raises(ValueError, match="need sign-in"):
        _setup(layout, Options(proxies=("10.0.0.5",)), Recorder(), _refuse)
    args = _arguments(_setup(layout, Options(), Recorder(), _refuse)[0])
    assert "--host 127.0.0.1" in args
    assert "--admin-password-file" not in args
    layout.admin_hash.write_text("scrypt$...\n")  # georeg admin-password, run by an admin
    args = _arguments(_setup(layout, Options(), Recorder(), _refuse)[0])
    assert f"--admin-password-file {layout.admin_hash}" in args
    assert "--ad-config" not in args


def test_wrong_ad_settings_are_refused(layout: Layout) -> None:
    given = layout.data.parent / "ad.json"
    given.parent.mkdir(parents=True)
    given.write_text(json.dumps({"url": "ldap://dc.example.test"}))
    with pytest.raises(ValueError, match=r"ad\.json"):
        _setup(layout, Options(ad_config=given), Recorder(), _refuse)
    assert not layout.ad_config.exists()


def test_a_worker_uses_the_coordinators_database(layout: Layout) -> None:
    options = Options(role="worker", dsn="georeg@coord.example:55433/postgres",
                      account=ACCOUNT)  # fmt: skip
    with pytest.raises(ValueError, match="DBPASSWORDFILE"):
        _setup(layout, options, Recorder(), lambda _: None)
    copied = layout.data.parent / "admin-only" / "db.txt"
    copied.parent.mkdir()
    copied.write_bytes("\ufeffs3cret\r\n".encode())  # as Notepad saves it
    run = Recorder()
    (xml,) = _setup(layout, replace(options, password_source=copied), run, lambda _: None)
    assert read_password(layout.password_file) == "s3cret"
    assert xml.name == f"{WORKER}.xml"
    args = _arguments(xml)
    assert args.startswith("-I -m georeg.cli worker --dsn georeg@coord.example:55433/postgres")
    assert _root(xml).find("depend") is None
    assert not any(c[0].endswith("initdb.exe") for c in run.calls)


def test_a_worker_reaches_the_coordinator_through_the_sites_nginx(layout: Layout) -> None:
    """The way into an OpenShift site (ADR 0018): a token, no database login."""
    urls = ("https://georeg.example.test", "https://standby.example.test")
    options = Options(role="worker", account=ACCOUNT, roots=("work=\\\\srv\\work",),
                      coordinators=urls)  # fmt: skip
    with pytest.raises(ValueError, match="WORKERTOKENFILE"):
        _setup(layout, options, Recorder(), lambda _: None)
    given = layout.data.parent / "admin-only"
    given.mkdir()
    (given / "token.txt").write_bytes("\ufefftok-123\r\n".encode())  # as Notepad saves it
    (given / "ca.pem").write_text("-----BEGIN CERTIFICATE-----\n")
    run = Recorder()
    (xml,) = _setup(layout, replace(options, token_source=given / "token.txt",
                                    ca_source=given / "ca.pem"), run, lambda _: None)  # fmt: skip
    assert layout.worker_token.read_text(encoding="utf-8") == "tok-123\n"
    assert layout.ca_file.read_text() == "-----BEGIN CERTIFICATE-----\n"
    args = _arguments(xml)
    assert args.startswith("-I -m georeg.cli worker --coordinator https://georeg.example.test "
                           "--coordinator https://standby.example.test --token-file ")  # fmt: skip
    assert f"--ca-file {layout.ca_file}" in args.replace('"', "")
    for absent in ("--dsn", "--password-file", "--cache"):
        assert absent not in args
    assert "--root" in args
    # georeg drain asks it to finish its tasks first (an update, a reboot): the account
    # may remove the file, and its warnings go to the Event Log too
    assert f"--drain-file {layout.drain_file}" in args.replace('"', "")
    assert layout.drain_file.parent.is_dir()
    assert any(str(layout.drain_file.parent) in c and "/grant:r" in c for c in run.calls)
    assert 'name="GEOREG_EVENT_LOG" value="georeg"' in xml.read_text()
    assert not layout.password_file.exists()
    # Run again with nothing given: the token and the CA copied before are kept.
    (xml,) = _setup(layout, options, Recorder(), lambda _: None)
    assert "--ca-file" in _arguments(xml)
    # CAFILE=none: back to Windows' own trust store.
    (xml,) = _setup(layout, replace(options, ca_source="none"), Recorder(), lambda _: None)
    assert "--ca-file" not in _arguments(xml)
    assert not layout.ca_file.exists()


def test_a_file_that_is_not_a_pem_certificate_is_refused_as_the_ca(layout: Layout) -> None:
    layout.worker_token.parent.mkdir(parents=True)
    layout.worker_token.write_text("tok\n")
    wrong = layout.data.parent / "ca.cer"
    wrong.write_bytes(b"0\x82\x03\x08")  # DER
    options = Options(role="worker", account=ACCOUNT, roots=("work=C:\\w",), ca_source=wrong,
                      coordinators=("https://georeg.example.test",))  # fmt: skip
    with pytest.raises(ValueError, match="no PEM certificate"):
        _setup(layout, options, Recorder(), lambda _: None)
    assert not layout.ca_file.exists()


def test_a_worker_without_the_share_keeps_a_cache(layout: Layout) -> None:
    layout.worker_token.parent.mkdir(parents=True)
    layout.worker_token.write_text("tok\n")
    options = Options(role="worker", account=ACCOUNT, cache_gb=2**-10,
                      coordinators=("https://georeg.example.test",))  # fmt: skip
    run = Recorder()
    (xml,) = _setup(layout, options, run, lambda _: None)
    args = _arguments(xml).replace('"', "")
    assert f"--cache {layout.cache} --cache-gb 0.0009765625" in args  # every digit kept
    assert "--ca-file" not in args
    assert "--root" not in args
    assert layout.cache.is_dir()
    assert any(c[:2] == ["icacls", str(layout.cache)] and f"{ACCOUNT}:(OI)(CI)M" in c
               for c in run.calls)  # fmt: skip


def test_the_cli_passes_a_remote_workers_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("georeg.install_check.findings", lambda command, args: iter(()))
    args = build_parser().parse_args(
        ["setup-windows", "--home", "h", "--data", "d", "--role", "worker", "--dsn", "none ",
         "--coordinators", "https://a.example.test;https://b.example.test;",
         "--token-source", "t.txt ", "--ca-source", "None ", "--cache-gb", "20 "]
    )  # fmt: skip
    seen: list[Options] = []

    def fake(layout: Layout, options: Options) -> list[Path]:
        seen.append(options)
        layout.logs.mkdir(parents=True, exist_ok=True)
        return []

    monkeypatch.setattr("georeg.deploy.windows.setup", fake)
    assert args.fn(args) == 0
    (options,) = seen
    assert options.coordinators == ("https://a.example.test", "https://b.example.test")
    assert (options.dsn, options.token_source, options.ca_source) == ("", Path("t.txt"), "none")
    assert options.cache_gb == 20.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"role": "router"}, "role"),
        ({"role": "worker"}, "COORDINATOR .* or DSN"),
        (
            {"role": "worker", "dsn": "u@h:1/d", "coordinators": ("https://g.example.test",)},
            "one of them",
        ),
        ({"coordinators": ("https://g.example.test",)}, "for a worker"),
        ({"role": "worker", "coordinators": ("ftp://g.example.test",)}, "https://host"),
        ({"role": "worker", "coordinators": ("http://g.example.test",)}, "plain http"),
        ({"role": "worker", "coordinators": ("https://g.example.test",)}, "needs it"),
        (
            {"role": "worker", "coordinators": ("https://g.example.test",), "cache_gb": 0.0},
            "1 MB at least",
        ),
        ({"role": "worker", "dsn": "u@h:1/d", "cache_gb": 10.0}, "CACHEGB is for"),
        ({"roots": ("work",)}, "name=folder"),
        ({"roots": ("work=relative",)}, "absolute"),
        ({"roots": ("Work=C:\\w",)}, "lower-case"),
        ({"roots": ("w=C:\\a", "w=C:\\b")}, "twice"),
        ({"role": "worker", "dsn": "not-a-dsn"}, "user@host"),
        ({"port": 0}, "ports"),
        ({"proxies": ("nginx.example.test",)}, "address or a network"),
        ({"public_hosts": ("https://georeg.example.test",)}, "host name"),
    ],
)
def test_bad_choices_are_refused(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Options(**kwargs)  # type: ignore[arg-type]


def test_an_empty_password_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "db.txt").write_text("\n")
    with pytest.raises(ValueError, match="no password"):
        read_password(tmp_path / "db.txt")
    (tmp_path / "db.txt").write_bytes("pw\r\n".encode("utf-16"))  # Windows PowerShell 5.1's >
    assert read_password(tmp_path / "db.txt") == "pw"


def test_the_data_folder_is_closed_before_anything_is_written_in_it(layout: Layout) -> None:
    run = Recorder()
    _setup(layout, Options(account=".\\georegsvc"), run, lambda _: None)
    assert run.calls[0][:3] == ["icacls", str(layout.data), "/setowner"]
    assert run.calls[1][:3] == ["icacls", str(layout.data), "/reset"]
    first_grant = run.calls[2]
    assert first_grant[1] == str(layout.data)
    assert first_grant[-1].endswith(":(OI)(CI)RX")  # the services' account reads only
    assert not first_grant[-1].startswith(".")  # .\\user named by this computer
    restricted = [c[1] for c in run.calls if "/grant:r" in c]
    assert restricted.index(str(layout.password_file.parent)) < restricted.index(str(layout.pgdata))


@pytest.mark.parametrize(
    ("account", "sid"),
    [("LocalSystem", "*S-1-5-18"), ("NT AUTHORITY\\Network Service", "*S-1-5-20")],
)
def test_built_in_accounts_are_named_by_sid(layout: Layout, account: str, sid: str) -> None:
    run = Recorder()
    _setup(layout, Options(account=account), run, _refuse)
    assert all(c[-1].startswith(sid) for c in run.calls if "/grant:r" in c)


def test_the_cli_reads_the_password_file() -> None:
    args = build_parser().parse_args(["worker", "--dsn", "u@h:1/d", "--password-file", "p"])
    assert args.password_file == Path("p")
    setup_args = build_parser().parse_args(
        ["setup-windows", "--home", "h", "--data", "d", "--roots", "a=x; b=y"]
    )
    assert setup_args.account == DEFAULT_ACCOUNT


def test_a_data_folder_another_user_made_is_refused(layout: Layout) -> None:
    """Any user may create folders in ProgramData: a planted database, password or
    service configuration must not be taken over."""
    planted = layout.data / "secrets" / "db.txt"
    planted.parent.mkdir(parents=True)
    planted.write_text("chosen-by-someone-else\n")
    run = Recorder()
    with pytest.raises(ValueError, match="owned by other users"):
        setup(layout, Options(), run, _refuse,
              lambda paths, account: [p for p in paths if p == planted])  # fmt: skip
    assert run.calls == []  # nothing changed


def test_every_explicit_right_under_the_data_folder_is_reset(layout: Layout) -> None:
    run = Recorder()
    _setup(layout, Options(), run, _refuse)
    assert ["icacls", str(layout.data), "/reset", "/T", "/C", "/Q"] in run.calls


def test_a_closed_data_folder_is_checked_only_at_the_top(layout: Layout) -> None:
    """Every file is checked and every right reset the first time; afterwards, inside a
    folder only administrators may write to, the top and the marker suffice (a large
    database is not walked on every upgrade)."""
    seen: list[list[Path]] = []

    def foreign(paths: list[Path], account: str) -> list[Path]:
        seen.append(paths)
        return []

    layout.data.mkdir(parents=True)
    (layout.data / "old.log").write_text("x")
    first = Recorder()
    setup(layout, Options(), first, _refuse, foreign)
    assert layout.data / "old.log" in seen[0]
    assert any("/reset" in c for c in first.calls)
    again = Recorder()
    setup(layout, Options(), again, _refuse, foreign)
    assert seen[1] == [layout.data, layout.data / ".closed"]
    assert not any("/reset" in c or "/setowner" in c for c in again.calls)


def test_the_checks_read_what_the_install_will_copy_in(layout: Layout) -> None:
    worker = Options(role="worker", coordinators=("https://g.example.test",),
                     token_source=Path("t.txt"), ca_source=Path("ca.pem"),
                     cache_gb=5.0)  # fmt: skip
    assert check_argv(layout, worker) == [
        "worker", "--coordinator", "https://g.example.test", "--token-file", "t.txt",
        "--ca-file", "ca.pem"]  # fmt: skip
    layout.ca_file.parent.mkdir(parents=True)
    layout.ca_file.write_text("planted before any install")
    again = replace(worker, token_source=None, ca_source=None)
    assert "--ca-file" not in check_argv(layout, again)  # the folder was never closed
    (layout.data / ".closed").touch()  # an upgrade keeps the last install's
    assert check_argv(layout, again)[4:] == [str(layout.worker_token), "--ca-file",
                                             str(layout.ca_file)]  # fmt: skip
    assert "--ca-file" not in check_argv(layout, replace(again, ca_source=FORGET))
    assert check_argv(layout, Options(role="worker", dsn="u@h:1/d")) == ["worker", "--dsn",
                                                                         "u@h:1/d"]  # fmt: skip
    coordinator = Options(roots=("work=C:\\work",), ad_config=Path("ad.json"))
    assert check_argv(layout, coordinator) == [
        "serve", "--workers", "auto", "--ad-config", "ad.json",
        "--root", "work=C:\\work"]  # fmt: skip


@pytest.mark.parametrize(("checks", "code"), [("", 1), ("warn ", 0)])
def test_failed_install_checks_stop_the_install_before_it_changes_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    checks: str, code: int,
) -> None:  # fmt: skip
    from georeg import cli  # noqa: PLC0415

    ran: list[Options] = []

    def fake(layout: Layout, options: Options) -> list[Path]:
        ran.append(options)
        layout.logs.mkdir(parents=True)
        return []

    monkeypatch.setattr("georeg.deploy.windows.setup", fake)
    data = tmp_path / "data"
    assert cli.main(["setup-windows", "--home", "h", "--data", str(data), "--no-basemap",
                     "--roots", "work=C:\\not-mounted;", "--checks", checks]) == code  # fmt: skip
    out, err = capsys.readouterr()
    assert "FAIL  share" in out  # into the MSI's log
    assert ("CHECKS=warn" in err) is (code == 1)
    assert len(ran) == (code == 0)  # stopped: nothing changed
    kept = data / "logs" / "install-check.txt"  # once installed
    assert ("FAIL  share" in kept.read_text()) if ran else not kept.exists()


def test_checks_is_warn_or_nothing() -> None:
    from georeg import cli  # noqa: PLC0415

    with pytest.raises(ValueError, match="CHECKS is warn"):
        cli.cmd_setup_windows(build_parser().parse_args(
            ["setup-windows", "--home", "h", "--data", "d", "--checks", "skip"]))  # fmt: skip


def test_none_clears_a_choice_the_last_install_made() -> None:
    assert listed("10.0.0.5; 10.1.0.0/24;") == ("10.0.0.5", "10.1.0.0/24")
    assert listed("none;") == ()
    assert listed(" NONE ") == ()
    assert listed(";") == ()


def test_the_msi_removes_the_rule_setup_adds() -> None:
    wxs = Path(__file__).parents[2] / "packaging" / "windows" / "georeg.wxs"
    assert f"name={FIREWALL_RULE}" in wxs.read_text(encoding="utf-8")


def test_defender_exclusions_are_this_machines_folders(tmp_path: Path) -> None:
    from georeg.deploy.windows import defender  # noqa: PLC0415

    layout = Layout(tmp_path / "Program Files" / "geo'reg\u2019s", tmp_path / "data")
    ran: list[list[str]] = []
    defender(layout, None, add=True, run=lambda argv: ran.append(list(argv)))
    defender(layout, None, add=False, run=lambda argv: ran.append(list(argv)))
    (add, remove) = ran
    assert add[0].endswith("powershell.exe")
    assert add[1:4] == ["-NoProfile", "-NonInteractive", "-Command"]
    assert add[4].startswith("Add-MpPreference -ExclusionPath ")
    assert remove[4].startswith("Remove-MpPreference -ExclusionPath ")
    for folder in (layout.pgdata, layout.numba, layout.cache):
        assert f"'{folder}'" in add[4]
    assert "geo''reg\u2019\u2019s" in add[4]  # a quote in a path stays in the string
    assert "-ExclusionProcess '" in add[4]
    assert "postgres.exe'" in add[4]


@pytest.mark.parametrize(("given", "added"), [("", None), ("1 ", True), ("0", False)])
def test_av_exclusions_are_added_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, given: str, added: bool | None
) -> None:
    from georeg import cli  # noqa: PLC0415

    seen: list[Options] = []

    def fake(layout: Layout, options: Options) -> list[Path]:
        seen.append(options)
        layout.logs.mkdir(parents=True)
        return []

    monkeypatch.setattr("georeg.deploy.windows.setup", fake)
    argv = ["setup-windows", "--home", "h", "--data", str(tmp_path / "d"), "--no-basemap",
            "--checks", "warn", "--av-exclusions", given]  # fmt: skip
    assert cli.main(argv) == 0
    assert seen[0].defender is added


def test_no_defender_is_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import subprocess  # noqa: PLC0415

    from georeg import cli  # noqa: PLC0415

    def fail(layout: Layout, role: str | None, *, add: bool, run: object = None) -> None:
        raise subprocess.CalledProcessError(1, "powershell.exe")

    monkeypatch.setattr("georeg.deploy.windows.defender", fail)
    argv = ["defender-exclusions", "--remove", "--home", "h", "--data", str(tmp_path)]
    assert cli.main(argv) == 1
    assert "were not removed" in capsys.readouterr().err


def test_av_exclusions_is_1_or_0() -> None:
    from georeg import cli  # noqa: PLC0415

    argv = ["setup-windows", "--home", "h", "--data", "d", "--av-exclusions", "none"]
    with pytest.raises(ValueError, match="AVEXCLUSIONS is 1"):
        cli.cmd_setup_windows(build_parser().parse_args(argv))


def test_a_worker_excludes_no_database() -> None:
    from georeg.deploy.windows import defender_exclusions  # noqa: PLC0415

    layout = Layout(Path("h"), Path("d"))
    folders, processes = defender_exclusions(layout, "worker")
    assert (folders, processes) == ([layout.numba, layout.cache], [])
    folders, processes = defender_exclusions(layout, "coordinator")
    assert layout.cache not in folders
    assert layout.pgdata in folders
    assert processes


@pytest.mark.parametrize(("choice", "verb"), [(None, None), (True, "Add"), (False, "Remove")])
def test_setup_adds_the_defender_exclusions_when_asked(
    layout: Layout, choice: bool | None, verb: str | None
) -> None:
    run = Recorder()
    _setup(layout, Options(defender=choice), run, _refuse)
    asked = [c[4] for c in run.calls if c[0].endswith("powershell.exe")]
    assert asked == ([] if verb is None else [asked[0]])
    if verb:
        assert asked[0].startswith(f"{verb}-MpPreference")
