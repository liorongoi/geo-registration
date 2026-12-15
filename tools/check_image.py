"""Check a built georeg image runs as OpenShift's restricted policy runs it (NFR-OPS-010).

OpenShift starts a container as a random user ID in group 0 and refuses root. So the
image must name a numeric non-root user in group 0, run as some other random user ID,
let that user write its home and caches (group 0 owns them), keep nothing
world-writable, and import what its role needs.

Usage: ``python tools/check_image.py IMAGE [--import MODULE ...]``
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Any

#: The user ID OpenShift might give; any ID outside the image's own must work.
RANDOM_UID = 1000680000

#: Runs inside the image: who it runs as, what it can write, what imports.
PROBE = r"""
import importlib, json, os, stat, sys
skip = {"/proc", "/sys", "/dev", "/run"}
loose = []
for top, dirs, files in os.walk("/"):
    dirs[:] = [d for d in dirs if os.path.join(top, d) not in skip]
    for name in dirs + files:
        path = os.path.join(top, name)
        try:
            st = os.lstat(path)
        except OSError:
            continue
        sticky_dir = stat.S_ISDIR(st.st_mode) and st.st_mode & stat.S_ISVTX
        if stat.S_ISLNK(st.st_mode) or sticky_dir:
            continue
        if st.st_mode & stat.S_IWOTH:
            loose.append(path)
failed = {}
for module in sys.argv[1:]:
    try:
        importlib.import_module(module)
    except Exception as error:
        failed[module] = repr(error)
print(json.dumps({
    "uid": os.getuid(), "gid": os.getgid(),
    "writable": {k: os.access(os.environ.get(k, "/"), os.W_OK)
                 for k in ("HOME", "NUMBA_CACHE_DIR")},
    "world_writable": loose[:20], "import_failed": failed,
}))
"""


def config_problems(config: dict[str, Any]) -> list[str]:
    """What is wrong with the image's own settings (``docker image inspect``)."""
    user = str(config.get("User") or "")
    uid, _, gid = user.partition(":")
    problems = []
    if not uid.isdigit() or int(uid) == 0:
        problems.append(f"the image's user must be a numeric non-root ID, not {user!r}")
    if gid != "0":
        problems.append(f"the image's group must be 0 (OpenShift's), not {gid or 'unset'!r}")
    if (config.get("Entrypoint") or [None])[0] != "georeg":
        problems.append(f"the entrypoint must be georeg, not {config.get('Entrypoint')!r}")
    return problems


def probe_problems(probe: dict[str, Any]) -> list[str]:
    """What is wrong in the running container, from :data:`PROBE`'s report."""
    problems = []
    if (probe["uid"], probe["gid"]) != (RANDOM_UID, 0):
        problems.append(f"ran as {probe['uid']}:{probe['gid']}, not {RANDOM_UID}:0")
    problems += [
        f"{k} is not writable by a random user" for k, ok in probe["writable"].items() if not ok
    ]
    problems += [f"world-writable: {path}" for path in probe["world_writable"]]
    problems += [f"import {m} failed: {e}" for m, e in probe["import_failed"].items()]
    return problems


def _docker(*args: str) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, check=False)
    if done.returncode:
        raise SystemExit(f"docker {args[0]} failed: {done.stderr.strip()}")
    return done.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image")
    parser.add_argument("--import", dest="modules", action="append", default=["georeg.cli"])
    args = parser.parse_args(argv)
    config = json.loads(_docker("image", "inspect", "--format", "{{json .Config}}", args.image))
    report = _docker(
        "run", "--rm", "--network", "none", "--user", f"{RANDOM_UID}:0",
        "--entrypoint", "python", args.image, "-c", PROBE, *args.modules,
    )  # fmt: skip
    problems = config_problems(config) + probe_problems(json.loads(report))
    for problem in problems:
        print(f"{args.image}: {problem}", file=sys.stderr)
    if not problems:
        print(f"{args.image}: runs as a random user in group 0; imports {', '.join(args.modules)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
