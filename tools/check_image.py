"""Check a built georeg image runs as OpenShift's restricted policy runs it (NFR-OPS-010).

OpenShift starts a container as a random user ID in group 0 and refuses root. So the
image must name a numeric non-root user in group 0, run as some other random user ID,
let that user write its home and caches (group 0 owns them), keep nothing
world-writable, import what its role needs and hold the matcher weights.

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

#: Every world-writable file or directory, save links and sticky directories (/tmp).
FIND_LOOSE = ["/", "-xdev", "-perm", "-o+w", "!", "-type", "l", "!", "(", "-type", "d",
              "-perm", "-1000", ")", "-print"]  # fmt: skip

#: Runs inside the image as the random user: who it runs as, what it can write, what
#: imports; its report is the last line it prints.
PROBE = r"""
import importlib, json, os, sys
failed = {}
for module in sys.argv[1:]:
    try:
        importlib.import_module(module)
    except Exception as error:
        failed[module] = repr(error)
from georeg.matching.learned import weights_missing
print(json.dumps({
    "uid": os.getuid(), "gid": os.getgid(),
    "writable": {k: os.access(os.environ.get(k, "/"), os.W_OK)
                 for k in ("HOME", "NUMBA_CACHE_DIR")},
    "import_failed": failed, "weights_missing": weights_missing(),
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
    problems += [f"import {m} failed: {e}" for m, e in probe["import_failed"].items()]
    if probe["weights_missing"]:
        problems.append(f"the image lacks {probe['weights_missing']}")
    return problems


def parse_report(output: str) -> dict[str, Any]:
    """The probe's report: its last line, after anything the imports printed."""
    try:
        report: dict[str, Any] = json.loads(output.splitlines()[-1])
    except (IndexError, ValueError):
        raise SystemExit(
            f"the probe printed no report; its output ended: {output[-500:]!r}"
        ) from None
    return report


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
    run = ("run", "--rm", "--network", "none")
    config = json.loads(_docker("image", "inspect", "--format", "{{json .Config}}", args.image))
    report = _docker(*run, "--user", f"{RANDOM_UID}:0", "--entrypoint", "python", args.image,
                     "-c", PROBE, *args.modules)  # fmt: skip
    # As root, so no folder is hidden from the search.
    loose = _docker(*run, "--user", "0", "--entrypoint", "find", args.image, *FIND_LOOSE)
    problems = config_problems(config) + probe_problems(parse_report(report))
    problems += [f"world-writable: {path}" for path in loose.split()]
    for problem in problems:
        print(f"{args.image}: {problem}", file=sys.stderr)
    if not problems:
        print(f"{args.image}: runs as a random user in group 0; imports {', '.join(args.modules)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
