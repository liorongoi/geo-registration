"""The air-gapped bundle (ADR 0019): every image, the chart and the observability files a
site without the internet needs, packed on a connected machine and carried in.

Usage::

    python tools/airgap.py images --georeg-registry R        # the image list, one a line
    python tools/airgap.py imageset --georeg-registry R --ocp 4.18 [--chart TGZ]
    python tools/airgap.py bundle OUT --georeg-registry R --ocp 4.18
    python tools/airgap.py buildkit OUT                       # to build the images inside
    python tools/airgap.py check                              # CI: the list and the chart

How the bundle is mirrored and installed: deploy/airgap/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

REPO = Path(__file__).resolve().parents[1]
CHART = REPO / "deploy" / "helm" / "georeg"
LIST = REPO / "deploy" / "airgap" / "images.toml"
OBSERVABILITY = REPO / "deploy" / "observability"
#: The Linux package's set-up, run with a site host's own python3 (stdlib only).
LINUX_SETUP = REPO / "src" / "georeg" / "deploy" / "linux.py"
#: The Linux database hosts' files (Patroni, HAProxy).
PATRONI = REPO / "deploy" / "linux" / "patroni"

#: The images' build: its Containerfile, the build tools, the matcher weights and the
#: web app's packages (the build kit carries what each fetches).
CONTAINERFILE = REPO / "packaging" / "container" / "Containerfile"
BUILD_REQUIREMENTS = REPO / "packaging" / "container" / "build-requirements.txt"
WEIGHTS = REPO / "src" / "georeg" / "matching" / "weights.toml"
WEB = REPO / "web"
#: What the image's build sources from the kit (mounted at /offline): no index for pip, uv
#: or npm, only the kit's files (hashes still checked).
OFFLINE_ENV = """\
export GEOREG_OFFLINE=1
export PIP_NO_INDEX=1 PIP_FIND_LINKS=/offline/wheels
export UV_NO_INDEX=1 UV_FIND_LINKS=/offline/wheels
export npm_config_offline=true npm_config_cache=/offline/npm-cache
"""
#: What the kit's packages are made from: they must be the commit's.
KIT_INPUTS = (REPO / "uv.lock", BUILD_REQUIREMENTS, WEB / "package-lock.json", WEIGHTS,
              CONTAINERFILE)  # fmt: skip
#: The machine the kit's wheels are for: the images' base, Debian 12 (glibc 2.36, so every
#: manylinux up to 2.36: pip takes only the platforms named), CPython 3.12, x86-64.
WHEEL_TARGET = (
    "--python-version", "3.12", "--implementation", "cp",
    "--abi", "cp312", "--abi", "abi3", "--abi", "none",
    *(arg for glibc in range(17, 37) for arg in ("--platform", f"manylinux_2_{glibc}_x86_64")),
    "--platform", "manylinux2014_x86_64", "--platform", "linux_x86_64", "--platform", "any",
)  # fmt: skip

#: A third-party image as the bundle needs it: a registry host, a tag and a digest.
PINNED = re.compile(r"^[a-z0-9.-]+\.[a-z]{2,}(?::\d+)?/[a-z0-9._/-]+:[\w.-]+@sha256:[0-9a-f]{64}$")

#: The cluster APIs the chart may use, so a render shows every image it can name (the
#: chart tests render with the same).
APIS = ("monitoring.coreos.com/v1/ServiceMonitor", "keda.sh/v1alpha1/ScaledObject")

#: The registry the check renders the chart with, standing for the site's mirror.
SITE_REGISTRY = "registry.site.example/georeg"

#: The hosts a file may name: the site's own (the examples a site replaces), the
#: cluster's services, this machine, and template placeholders.
LOCAL_HOST = re.compile(
    r"^([<{%].*|.*\.site\.example|.*\.svc\.cluster\.local|localhost|127\.0\.0\.1)$"
)

#: Object storage, which no site has (Lior, 14 Dec): S3 and its look-alikes, Google's
#: and Azure's.
OBJECT_STORAGE = re.compile(
    r"\b(s3|amazonaws|minio|gcs|googleapis|azure|blob\.core\.windows\.net)\b", re.I
)

#: Comments, which may say what is not there ("no S3"): lines or line ends after #, ; or
#: //. The chart is checked rendered, where Helm's own comments are gone.
COMMENT = re.compile(r"^\s*(#|;|//).*$|\s#\s.*$", re.M)


def load(path: Path = LIST) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def images(registry: str, listed: dict[str, Any]) -> list[str]:
    """Every image a site mirrors: georeg's own (named and tagged as the chart names
    them) from ``registry``, then the listed ones."""
    values = yaml.safe_load((CHART / "values.yaml").read_text())["image"]
    tag = values["tag"] or yaml.safe_load((CHART / "Chart.yaml").read_text())["appVersion"]
    own = [f"{registry.rstrip('/')}/{values[role]}:{tag}" for role in ("coordinator", "worker")]
    return own + [entry["ref"] for entry in listed.get("image", [])]


def imageset(registry: str, ocp: str, listed: dict[str, Any],
             chart: Path | None = None) -> dict[str, Any]:  # fmt: skip
    """oc-mirror's ImageSetConfiguration (v2): the images, the operators from the cluster
    version's catalogs, and the packaged chart."""
    if not re.fullmatch(r"4\.\d+", ocp):
        raise ValueError(f"--ocp is OpenShift's version, as 4.18, got {ocp!r}")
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


def render(values: Path) -> str:
    """The chart for a site's values, as the mirror's registry would serve it."""
    command = ["helm", "template", "georeg", str(CHART), "-n", "georeg",
               "--kube-version", "1.30.0", "-f", str(values),
               "--set", f"image.registry={SITE_REGISTRY}"]  # fmt: skip
    for api in APIS:
        command += ["--api-versions", api]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def named_images(rendered: str) -> set[str]:
    """Every ``image`` and ``imageName`` in rendered manifests."""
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

    for doc in yaml.safe_load_all(rendered):
        walk(doc)
    return found


def outside(name: object, text: str) -> list[str]:
    """Every place ``text`` points at the internet or at object storage."""
    text = COMMENT.sub("", text)
    found = [f"{name}: names {host}, outside the site"
             for host in re.findall(r"\b[a-z][a-z0-9+.-]*://([^/:'\"\s)]+)", text)
             if not LOCAL_HOST.match(host)]  # fmt: skip
    return found + [f"{name}: names {m.group(0)}, object storage"
                    for m in OBJECT_STORAGE.finditer(text)]  # fmt: skip


def list_problems(listed: dict[str, Any]) -> list[str]:
    """What keeps the list from naming exactly one pinned copy of each image."""
    entries = listed.get("image", [])
    found = [f"{e.get('name', '?')}: {e.get('ref')!r} is not registry/name:tag@sha256:…"
             for e in entries if not PINNED.match(str(e.get("ref", "")))]  # fmt: skip
    repositories = [_repository(str(e.get("ref", ""))) for e in entries]
    for what, values in (("name", [e.get("name") for e in entries]), ("image", repositories)):
        found += [f"{v}: {what} listed twice" for v, n in sorted(Counter(values).items()) if n > 1]
    found += [f"an operator needs a package and a catalog: {op}"
              for op in listed.get("operator", [])
              if not (op.get("package") and op.get("catalog"))]  # fmt: skip
    return found


def problems(listed: dict[str, Any], sites: list[Path]) -> list[str]:
    """What keeps the bundle from being complete and exact (CI's check): the list, the
    chart rendered for each site (its images, its addresses), the observability files."""
    found = list_problems(listed)
    carried = set(images(SITE_REGISTRY, listed))
    for site in sites:
        rendered = render(site)
        found += [f"{site.name}: the chart runs {image}, which the bundle does not carry"
                  for image in sorted(named_images(rendered) - carried)]  # fmt: skip
        found += outside(f"the chart for {site.name}", rendered)
    for path in sorted(p for p in OBSERVABILITY.rglob("*") if p.is_file()):
        found += outside(path.relative_to(REPO), path.read_text(encoding="utf-8"))
    return found


def _repository(ref: str) -> str:
    """``registry/name`` of ``registry/name:tag@sha256:…``, a registry's port kept."""
    head, _, name = ref.split("@", maxsplit=1)[0].rpartition("/")
    return f"{head}/{name.split(':')[0]}"


def bundle(out: Path, registry: str, ocp: str, listed: dict[str, Any]) -> list[Path]:
    """The bundle's files in ``out`` (a new folder), with SHA256SUMS last."""
    out.mkdir(parents=True)
    subprocess.run(["helm", "package", str(CHART), "-d", str(out)], check=True,
                   capture_output=True)  # fmt: skip
    (chart,) = out.glob("georeg-*.tgz")
    (out / "images.txt").write_text("\n".join(images(registry, listed)) + "\n")
    config = imageset(registry, ocp, listed, Path(chart.name))
    (out / "imageset-config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copytree(OBSERVABILITY, out / "observability")
    shutil.copytree(PATRONI, out / "linux" / "patroni")
    shutil.copyfile(LINUX_SETUP, out / "linux" / "georeg-setup-linux.py")
    return _with_sums(out)


Run = Callable[[list[str], Path | None], None]


def _run(argv: list[str], cwd: Path | None) -> None:
    subprocess.run(argv, check=True, cwd=cwd)


def base_images(containerfile: Path = CONTAINERFILE) -> list[str]:
    """The base images the Containerfile builds from (its ARG defaults), which a site's
    registry must hold for a build inside."""
    return re.findall(r"^ARG \w+_IMAGE=(\S+)$", containerfile.read_text(), re.M)


def buildkit(out: Path, run: Run = _run) -> list[Path]:
    """What the images' build fetches, in ``out`` (a new folder), for a build with no
    internet (the Containerfile's "offline" context): the locked wheels and the build
    tools for the build machine, the web app's npm cache, the matcher weights, the
    source at this commit (a git bundle) and the base images to mirror; SHA256SUMS last.
    Every file is checked again where it is used: the wheels against uv.lock's hashes,
    the packages against package-lock.json's, the weights against weights.toml's."""
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise BuildKitError("make the build kit on Linux x86-64, as the images are built: "
                            "pip and npm pick packages for the machine they run on")  # fmt: skip
    if changed := _changed(KIT_INPUTS):
        raise BuildKitError(f"commit {', '.join(changed)} first: the kit's source is the "
                            "commit, and its packages must be that commit's")  # fmt: skip
    out.mkdir(parents=True)
    run(["git", "bundle", "create", str(out / "georeg.bundle"), "HEAD"], REPO)
    with tempfile.TemporaryDirectory() as tmp:
        requirements = Path(tmp) / "requirements.txt"  # the image's build exports its own
        run(["uv", "export", "--frozen", "--no-dev", "--no-emit-project", "--quiet",
             "--format", "requirements-txt", "-o", str(requirements)], REPO)  # fmt: skip
        run(["uv", "tool", "run", "--python", "3.12", "pip", "download", "--quiet",
             "--no-deps", "--require-hashes", "--only-binary=:all:", *WHEEL_TARGET,
             "-r", str(requirements), "-r", str(BUILD_REQUIREMENTS),
             "-d", str(out / "wheels")], None)  # fmt: skip
        # npm ci fills the cache; the tree it installs is dropped
        for name in ("package.json", "package-lock.json"):
            shutil.copyfile(WEB / name, Path(tmp) / name)
        run(["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund",
             "--os=linux", "--cpu=x64", "--libc=glibc",
             "--cache", str(out / "npm-cache")], Path(tmp))  # fmt: skip
    run([sys.executable, "-m", "georeg.data.cli", "fetch", str(WEIGHTS),
         "--root", str(out / "data")], REPO)  # fmt: skip
    (out / "base-images.txt").write_text("\n".join(base_images()) + "\n")
    (out / "offline.env").write_text(OFFLINE_ENV)
    return _with_sums(out)


class BuildKitError(RuntimeError):
    """A build kit that cannot be made here or now; says why."""


def _changed(paths: Sequence[Path]) -> list[str]:
    """Those of ``paths`` that differ from the commit (git status)."""
    found = subprocess.run(["git", "status", "--porcelain", "--", *map(str, paths)],
                           check=True, capture_output=True, text=True, cwd=REPO)  # fmt: skip
    return [line[3:] for line in found.stdout.splitlines()]


def _with_sums(out: Path) -> list[Path]:
    """Every file in ``out``, and SHA256SUMS of them written last (``sha256sum -c``)."""
    files = sorted(p for p in out.rglob("*") if p.is_file())
    sums = ""
    for p in files:
        with p.open("rb") as f:
            sums += (
                f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {p.relative_to(out).as_posix()}\n"
            )
    (out / "SHA256SUMS").write_text(sums)
    return [*files, out / "SHA256SUMS"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    registry = argparse.ArgumentParser(add_help=False)
    registry.add_argument(
        "--georeg-registry",
        required=True,
        help="where CI pushed georeg's images, as registry.example/georeg",
    )
    ocp = argparse.ArgumentParser(add_help=False)
    ocp.add_argument("--ocp", required=True, help="the cluster's OpenShift version, as 4.18")
    sub.add_parser("images", parents=[registry])
    sp = sub.add_parser("imageset", parents=[registry, ocp])
    sp.add_argument("--chart", type=Path, help="the packaged chart to carry too")
    sp = sub.add_parser("bundle", parents=[registry, ocp])
    sp.add_argument("out", type=Path, help="a new folder for the bundle")
    sp = sub.add_parser("buildkit", help="what the images' build fetches, for a build "
                        "inside the site (its own CI, with no internet)")  # fmt: skip
    sp.add_argument("out", type=Path, help="a new folder for the build kit")
    sub.add_parser("check", help="CI: every image pinned, the chart runs only those, and "
                   "nothing shipped points at the internet or at object storage")  # fmt: skip
    args = parser.parse_args(argv)
    listed = load()
    if args.command == "images":
        print("\n".join(images(args.georeg_registry, listed)))
    elif args.command == "imageset":
        print(yaml.safe_dump(imageset(args.georeg_registry, args.ocp, listed, args.chart),
                             sort_keys=False), end="")  # fmt: skip
    elif args.command in ("bundle", "buildkit"):
        try:
            if args.command == "bundle":
                written = bundle(args.out, args.georeg_registry, args.ocp, listed)
            else:
                written = buildkit(args.out)
        except FileExistsError:
            parser.error(f"{args.out} exists: give a new folder")
        except BuildKitError as exc:
            parser.error(str(exc))
        for path in written:
            print(f"wrote {path}")
    else:
        found = problems(listed, sorted((CHART / "ci").glob("*.yaml")))
        for line in found:
            print(line, file=sys.stderr)
        if found:
            return 1
        print("every image is pinned, the chart runs only those, and nothing shipped points "
              "outside the site")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
