"""The air-gapped bundle (ADR 0019): every image, the chart and the observability files a
site without the internet needs, packed on a connected machine and carried in.

Usage::

    python tools/airgap.py images --georeg-registry R        # the image list, one a line
    python tools/airgap.py imageset --georeg-registry R --ocp 4.18 [--chart TGZ]
    python tools/airgap.py bundle OUT --georeg-registry R --ocp 4.18
    python tools/airgap.py check                              # CI: the list and the chart

``bundle`` writes the packaged chart, the image list, oc-mirror's ImageSetConfiguration,
the observability files and SHA256SUMS into OUT. The images themselves are then mirrored
to disk with ``oc-mirror -c OUT/imageset-config.yaml file://OUT/mirror --v2`` (or copied
one by one from the image list with ``skopeo copy --all``) and from disk into the site's
registry; see deploy/airgap/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

REPO = Path(__file__).resolve().parents[1]
CHART = REPO / "deploy" / "helm" / "georeg"
LIST = REPO / "deploy" / "airgap" / "images.toml"
OBSERVABILITY = REPO / "deploy" / "observability"

#: georeg's own images, built by the CI job "images" (packaging/container/Containerfile).
OWN = ("georeg-coordinator", "georeg-worker")

#: A third-party image as the bundle needs it: a registry host, a tag and a digest.
PINNED = re.compile(r"^[a-z0-9.-]+\.[a-z]{2,}(?::\d+)?/[a-z0-9._/-]+:[\w.-]+@sha256:[0-9a-f]{64}$")

#: The cluster APIs the chart may use, so a render shows every image it can name.
APIS = ("monitoring.coreos.com/v1/ServiceMonitor", "keda.sh/v1alpha1/ScaledObject")


def load(path: Path = LIST) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def app_version() -> str:
    match = re.search(r'^appVersion:\s*"?([^"\s]+)"?', (CHART / "Chart.yaml").read_text(), re.M)
    if not match:
        raise ValueError("Chart.yaml has no appVersion")
    return match.group(1)


def own_images(registry: str, tag: str | None = None) -> list[str]:
    tag = tag or app_version()
    return [f"{registry.rstrip('/')}/{name}:{tag}" for name in OWN]


def images(registry: str, listed: dict[str, Any] | None = None) -> list[str]:
    """Every image a site mirrors: georeg's own from ``registry``, then the listed ones."""
    listed = listed if listed is not None else load()
    return own_images(registry) + [entry["ref"] for entry in listed.get("image", [])]


def imageset(registry: str, ocp: str, chart: Path | None = None,
             listed: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """oc-mirror's ImageSetConfiguration (v2): the images, the operators from the cluster
    version's catalogs, and the packaged chart."""
    if not re.fullmatch(r"4\.\d+", ocp):
        raise ValueError(f"--ocp is OpenShift's version, as 4.18, got {ocp!r}")
    listed = listed if listed is not None else load()
    catalogs: dict[str, list[dict[str, str]]] = {}
    for op in listed.get("operator", []):
        catalogs.setdefault(op["catalog"], []).append({"name": op["package"]})
    mirror: dict[str, Any] = {
        "operators": [{"catalog": f"registry.redhat.io/redhat/{catalog}:v{ocp}",
                       "packages": packages} for catalog, packages in catalogs.items()],
        "additionalImages": [{"name": ref} for ref in images(registry, listed)],
    }  # fmt: skip
    if chart is not None:
        mirror["helm"] = {"local": [{"name": "georeg", "path": str(chart)}]}
    return {"apiVersion": "mirror.openshift.io/v2alpha1", "kind": "ImageSetConfiguration",
            "mirror": mirror}  # fmt: skip


def rendered_images(values: Path, helm: str = "helm") -> set[str]:
    """The images the chart names for a site's values, every optional part on."""
    command = [helm, "template", "georeg", str(CHART), "-n", "georeg",
               "--kube-version", "1.30.0", "-f", str(values),
               "--set", "image.registry=registry.site.example/georeg"]  # fmt: skip
    for api in APIS:
        command += ["--api-versions", api]
    out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    found: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in {"image", "imageName"} and isinstance(value, str):
                    found.add(value)
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for doc in yaml.safe_load_all(out):
        walk(doc)
    return found


#: The hosts a shipped file may name: the site's own (the examples a site replaces), the
#: cluster's services, this machine, and placeholders.
LOCAL_HOST = re.compile(
    r"^([<{%].*|.*\.site\.example|.*\.svc\.cluster\.local|localhost|127\.0\.0\.1)$"
)

#: Object storage, which no site has (Lior, 14 Dec): S3 and its look-alikes, Google's
#: and Azure's.
OBJECT_STORAGE = re.compile(
    r"\b(s3|amazonaws|minio|gcs|googleapis|azure|blob\.core\.windows\.net)\b", re.I
)

#: Comments, which may say what is not there ("no S3"): Helm's {{/* */}} blocks, and lines
#: or line ends after #, ; or //.
COMMENT = re.compile(r"\{\{-?\s*/\*(?s:.*?)\*/\s*-?\}\}|^\s*(#|;|//).*$|\s#\s.*$", re.M)


def outside(paths: list[Path]) -> list[str]:
    """Every place a shipped file points at the internet or at object storage."""
    found = []
    for path in paths:
        text = COMMENT.sub("", path.read_text(encoding="utf-8"))
        name = path.relative_to(REPO) if path.is_relative_to(REPO) else path
        found += [f"{name}: names {host}, outside the site"
                  for host in re.findall(r"\b[a-z][a-z0-9+.-]*://([^/:'\"\s)]+)", text)
                  if not LOCAL_HOST.match(host)]  # fmt: skip
        found += [f"{name}: names {m.group(0)}, object storage"
                  for m in OBJECT_STORAGE.finditer(text)]  # fmt: skip
    return found


def shipped() -> list[Path]:
    """The files the bundle carries as they are: the observability files and the chart."""
    return sorted(p for root in (OBSERVABILITY, CHART) for p in root.rglob("*")
                  if p.is_file() and p.suffix != ".tgz")  # fmt: skip


def problems(listed: dict[str, Any], sites: list[Path], helm: str = "helm") -> list[str]:
    """What keeps the bundle from being complete and exact (CI's check)."""
    found = [f"{entry.get('name', '?')}: {entry.get('ref')!r} is not registry/name:tag@sha256:…"
             for entry in listed.get("image", [])
             if not PINNED.match(str(entry.get("ref", "")))]  # fmt: skip
    entries = listed.get("image", [])
    repositories = [_repository(str(e.get("ref", ""))) for e in entries]
    for what, values in (("name", [e.get("name") for e in entries]), ("image", repositories)):
        twice = sorted({v for v in values if values.count(v) > 1})
        found += [f"{v}: {what} listed twice" for v in twice]
    for op in listed.get("operator", []):
        if not (op.get("package") and op.get("catalog")):
            found.append(f"an operator needs a package and a catalog: {op}")
    found += outside(shipped())
    carried = set(images("registry.site.example/georeg", listed))
    for site in sites:
        for image in sorted(rendered_images(site, helm) - carried):
            found.append(f"{site.name}: the chart runs {image}, which the bundle does not carry")
    return found


def _repository(ref: str) -> str:
    """``registry/name`` of ``registry/name:tag@sha256:…``, a registry's port kept."""
    head, _, name = ref.split("@", maxsplit=1)[0].rpartition("/")
    return f"{head}/{name.split(':')[0]}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bundle(out: Path, registry: str, ocp: str, helm: str = "helm") -> list[Path]:
    """The bundle's files in ``out`` (made, and empty), with SHA256SUMS last."""
    out.mkdir(parents=True)
    subprocess.run([helm, "package", str(CHART), "-d", str(out)], check=True,
                   capture_output=True)  # fmt: skip
    (chart,) = out.glob("georeg-*.tgz")
    (out / "images.txt").write_text("\n".join(images(registry)) + "\n")
    # oc-mirror reads YAML, of which JSON is a part.
    config = imageset(registry, ocp, Path(chart.name))
    (out / "imageset-config.yaml").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copytree(OBSERVABILITY, out / "observability")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    sums = "".join(f"{_sha256(p)}  {p.relative_to(out).as_posix()}\n" for p in files)
    (out / "SHA256SUMS").write_text(sums)
    return [*files, out / "SHA256SUMS"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("images", "imageset", "bundle"):
        sp = sub.add_parser(name)
        if name == "bundle":
            sp.add_argument("out", type=Path, help="a new folder for the bundle")
        sp.add_argument(
            "--georeg-registry",
            required=True,
            help="where CI pushed georeg's images, as registry.example/georeg",
        )
        if name != "images":
            sp.add_argument("--ocp", required=True, help="the cluster's OpenShift version, 4.18")
        if name == "imageset":
            sp.add_argument("--chart", type=Path, help="the packaged chart to carry too")
    sub.add_parser(
        "check",
        help="CI: every image pinned, the chart runs only those, and "
        "no shipped file points at the internet or at object storage",
    )
    args = parser.parse_args(argv)
    if args.command == "images":
        print("\n".join(images(args.georeg_registry)))
    elif args.command == "imageset":
        print(json.dumps(imageset(args.georeg_registry, args.ocp, args.chart), indent=2))
    elif args.command == "bundle":
        if args.out.exists():
            parser.error(f"{args.out} exists: give a new folder")
        for path in bundle(args.out, args.georeg_registry, args.ocp):
            print(f"wrote {path}")
    else:
        found = problems(load(), sorted((CHART / "ci").glob("*.yaml")))
        for line in found:
            print(line, file=sys.stderr)
        if found:
            return 1
        print(
            "every image is pinned, the chart runs only those, and nothing shipped points "
            "outside the site"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
