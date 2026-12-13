"""Dataset manifests.

A manifest lists every file of a benchmark dataset by URL, with its SHA-256, size,
licence and source (also the matcher weights and the programs the Windows MSI bundles:
build inputs pinned the same way). Imagery is never committed to the repository: the manifest is, and
``georeg-data fetch`` rebuilds the dataset from it bit for bit. A *frozen* manifest
must carry a checksum and size for every file, and its version must change whenever
its contents do, so a benchmark result always names exactly the data it ran on.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,254}$")


class Role(StrEnum):
    IMAGE = "image"  # Level-1 image with RPC, to be registered
    REFERENCE = "reference"  # orthophoto or other trusted reference
    DSM = "dsm"  # height model
    GEOID = "geoid"  # geoid undulation grid, to convert DEM heights to ellipsoidal
    CHECKPOINTS = "checkpoints"  # independent check points or truth
    METADATA = "metadata"  # sidecar files (RPC text, XML, tarballs of metadata)
    MODEL = "model"  # learned matcher weights
    PROGRAM = "program"  # a third-party program an installer bundles


class ManifestError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Item:
    id: str
    role: Role
    url: str
    licence: str
    source: str
    sensor: str = ""
    sha256: str | None = None
    size: int | None = None
    #: Items that belong together (an image and its sidecars, say) share a group.
    group: str = ""
    notes: str = ""

    @property
    def filename(self) -> str:
        """Safe local file name taken from the URL path."""
        path = unquote(urlparse(self.url).path)
        name = "" if path.endswith("/") else PurePosixPath(path).name
        if not _SAFE_NAME_RE.match(name) or name in {".", ".."}:
            raise ManifestError(f"{self.id}: unsafe or empty file name {name!r} in URL")
        return name


def _item_errors(it: Item, *, frozen: bool) -> list[str]:
    errors: list[str] = []
    if not _ID_RE.match(it.id):
        errors.append(f"item id {it.id!r} must match {_ID_RE.pattern}")
    if urlparse(it.url).scheme != "https":
        errors.append(f"{it.id}: only https URLs are allowed")
    try:
        _ = it.filename
    except ManifestError as exc:
        errors.append(str(exc))
    if it.sha256 is not None and not _SHA_RE.match(it.sha256):
        errors.append(f"{it.id}: sha256 must be 64 lowercase hex characters")
    if it.size is not None and it.size < 0:
        errors.append(f"{it.id}: size must not be negative")
    if not it.licence.strip():
        errors.append(f"{it.id}: licence is required")
    if frozen and (it.sha256 is None or it.size is None):
        errors.append(f"{it.id}: frozen manifests need sha256 and size for every item")
    return errors


@dataclass(frozen=True, slots=True)
class Manifest:
    name: str
    version: str
    description: str
    frozen: bool
    items: tuple[Item, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        """Raise :class:`ManifestError` listing every problem found."""
        errors: list[str] = []
        if not _ID_RE.match(self.name):
            errors.append(f"dataset name {self.name!r} must match {_ID_RE.pattern}")
        if not _VERSION_RE.match(self.version):
            errors.append(f"version {self.version!r} must be MAJOR.MINOR.PATCH")
        seen: set[str] = set()
        for it in self.items:
            if it.id in seen:
                errors.append(f"duplicate item id {it.id!r}")
            seen.add(it.id)
            errors += _item_errors(it, frozen=self.frozen)
        if self.frozen and not self.items:
            errors.append("a frozen manifest must list at least one item")
        if errors:
            raise ManifestError("invalid manifest:\n  " + "\n  ".join(errors))

    def with_checksums(self, sums: dict[str, tuple[str, int]], version: str) -> Manifest:
        """Return a frozen copy carrying the given (sha256, size) per item id."""
        missing = [it.id for it in self.items if it.id not in sums]
        if missing:
            raise ManifestError(f"no checksum for: {', '.join(missing)}")
        items = tuple(replace(it, sha256=sums[it.id][0], size=sums[it.id][1]) for it in self.items)
        return replace(self, items=items, frozen=True, version=version)


_STR_FIELDS = ("id", "role", "url", "licence", "source", "sensor", "sha256", "group", "notes")


def _item_from_dict(d: dict[str, Any]) -> Item:
    known = set(Item.__dataclass_fields__)
    unknown = set(d) - known
    if unknown:
        raise ManifestError(f"unknown item keys: {sorted(unknown)}")
    for key in _STR_FIELDS:
        if key in d and not isinstance(d[key], str):
            raise ManifestError(f"item {d.get('id', '?')!r}: {key} must be a string")
    size = d.get("size")
    if size is not None and (isinstance(size, bool) or not isinstance(size, int)):
        raise ManifestError(f"item {d.get('id', '?')!r}: size must be an integer")
    try:
        return Item(**{**d, "role": Role(d["role"])})
    except (KeyError, TypeError, ValueError) as exc:
        raise ManifestError(f"bad item {d.get('id', '?')!r}: {exc}") from exc


def loads(text: str) -> Manifest:
    """Parse and validate a TOML manifest; raises :class:`ManifestError`."""
    try:
        data = tomllib.loads(text)
        ds = data["dataset"]
        for key in ("name", "version", "description"):
            if key in ds and not isinstance(ds[key], str):
                raise ManifestError(f"dataset {key} must be a string")
        m = Manifest(
            name=ds["name"],
            version=ds["version"],
            description=ds.get("description", ""),
            frozen=bool(ds.get("frozen", False)),
            items=tuple(_item_from_dict(d) for d in data.get("item", [])),
        )
    except (tomllib.TOMLDecodeError, KeyError, TypeError) as exc:
        raise ManifestError(f"cannot parse manifest: {exc}") from exc
    m.validate()
    return m


def load(path: Path) -> Manifest:
    """Read and validate a manifest file."""
    return loads(path.read_text(encoding="utf-8"))


def _toml_str(s: str) -> str:
    out = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    return f'"{out}"'


def leading_comments(text: str) -> str:
    """The comment block at the top of a manifest, kept when it is rewritten."""
    out = []
    for line in text.splitlines():
        if not line.startswith("#") and line.strip():
            break
        out.append(line)
    return "\n".join(out).strip() + "\n\n" if any(out) else ""


def dumps(m: Manifest, header: str = "") -> str:
    """Serialize to TOML (the stdlib reads TOML but cannot write it)."""
    lines = [header.rstrip("\n"), ""] if header else []
    lines += [
        "[dataset]",
        f"name = {_toml_str(m.name)}",
        f"version = {_toml_str(m.version)}",
        f"description = {_toml_str(m.description)}",
        f"frozen = {'true' if m.frozen else 'false'}",
    ]
    for it in m.items:
        lines += ["", "[[item]]"]
        for key in Item.__dataclass_fields__:
            value = getattr(it, key)
            if value is None or value == "":
                continue
            lines.append(f"{key} = {value if isinstance(value, int) else _toml_str(str(value))}")
    return "\n".join(lines) + "\n"
