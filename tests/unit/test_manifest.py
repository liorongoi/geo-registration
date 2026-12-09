from __future__ import annotations

from pathlib import Path

import pytest

from georeg.data import manifest as mf

SHA = "a" * 64

GOOD = """
[dataset]
name = "devbench"
version = "0.1.0"
description = "test set"

[[item]]
id = "wv3-a"
role = "image"
url = "https://example.org/data/WV3_A.NTF"
licence = "public release"
source = "IARPA MVS"
sensor = "WorldView-3"
"""


def test_load_good_manifest() -> None:
    m = mf.loads(GOOD)
    assert m.name == "devbench"
    assert not m.frozen
    assert m.items[0].role is mf.Role.IMAGE
    assert m.items[0].filename == "WV3_A.NTF"


def test_roundtrip_dump_and_freeze() -> None:
    m = mf.loads(GOOD)
    frozen = m.with_checksums({"wv3-a": (SHA, 42)}, "1.0.0")
    assert frozen.frozen
    assert frozen.version == "1.0.0"
    again = mf.loads(mf.dumps(frozen))
    assert again == frozen
    with pytest.raises(mf.ManifestError, match="no checksum"):
        m.with_checksums({}, "1.0.0")


def test_dump_escapes_strings() -> None:
    m = mf.loads(GOOD)
    tricky = mf.Manifest("x", "1.0.0", 'quote " back\\slash\nnew\ttab', False, m.items)
    assert mf.loads(mf.dumps(tricky)).description == tricky.description


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        (('name = "devbench"', 'name = "Dev Bench"'), "dataset name"),
        (('version = "0.1.0"', 'version = "1"'), "MAJOR.MINOR.PATCH"),
        (('id = "wv3-a"', 'id = "../evil"'), "item id"),
        (("https://example.org", "http://example.org"), "only https"),
        (("https://example.org", "file:///etc"), "only https"),
        (("data/WV3_A.NTF", "data/"), "unsafe"),
        (("data/WV3_A.NTF", "data/%2e%2e"), "unsafe"),
        (('licence = "public release"', 'licence = " "'), "licence is required"),
        (('role = "image"', 'role = "bogus"'), "bad item"),
        (('sensor = "WorldView-3"', 'sensor = "x"\nsha256 = "XYZ"'), "sha256 must"),
        (('sensor = "WorldView-3"', 'sensor = "x"\nsize = -1'), "negative"),
        (('sensor = "WorldView-3"', 'sensor = "x"\ncolour = "red"'), "unknown item keys"),
        (('description = "test set"', 'description = "x"\nfrozen = true'), "frozen manifests"),
        (("[dataset]", "[nodataset]"), "cannot parse"),
        (('licence = "public release"', "licence = 1"), "licence must be a string"),
        (('sensor = "WorldView-3"', 'sensor = "x"\nsize = "387"'), "size must be an integer"),
        (('sensor = "WorldView-3"', 'sensor = "x"\nsize = true'), "size must be an integer"),
        (('version = "0.1.0"', "version = 1"), "version must be a string"),
        (('name = "devbench"', 'name = "devbench'), "cannot parse"),
    ],
)
def test_invalid_manifests(patch: tuple[str, str], msg: str) -> None:
    with pytest.raises(mf.ManifestError, match=msg):
        mf.loads(GOOD.replace(*patch))


def test_duplicate_ids_and_empty_frozen() -> None:
    item = GOOD[GOOD.index("[[item]]") :]
    with pytest.raises(mf.ManifestError, match="duplicate"):
        mf.loads(GOOD + "\n" + item)
    empty = GOOD[: GOOD.index("[[item]]")].replace(
        'description = "test set"', 'description = ""\nfrozen = true'
    )
    with pytest.raises(mf.ManifestError, match="at least one"):
        mf.loads(empty)


def test_load_from_file(tmp_path: Path) -> None:
    p = tmp_path / "m.toml"
    p.write_text(GOOD)
    assert mf.load(p).name == "devbench"


def test_repository_manifests_are_valid() -> None:
    root = Path(__file__).resolve().parents[2] / "benchmarks" / "datasets"
    for path in sorted(root.glob("*.toml")):
        mf.load(path)


def test_leading_comments_survive_rewrite() -> None:
    text = "# header line\n#\n# second\n\n" + GOOD.lstrip()
    header = mf.leading_comments(text)
    assert header.startswith("# header line")
    out = mf.dumps(mf.loads(text), header)
    assert out.startswith("# header line\n#\n# second\n\n[dataset]")
    assert mf.loads(out) == mf.loads(text)
    assert mf.leading_comments(GOOD) == ""
