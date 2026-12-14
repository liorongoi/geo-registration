"""Licence gate for shipped (runtime) dependencies, SRS 2.3 and NFR-AUD-002.

Every runtime dependency must carry a licence on the allow-list. Copyleft licences
that would bind the product (GPL, AGPL) and non-commercial terms fail the build, as
does any package whose licence cannot be read, unless it is reviewed and listed in
``REVIEWED`` below with a reason. Development tools are not shipped and not checked.

Usage: ``uv export --no-dev --no-hashes --no-emit-project --format requirements-txt \
    | python tools/check_licenses.py -``
"""

from __future__ import annotations

import re
import sys
from importlib import metadata

ALLOWED = re.compile(
    r"apache|bsd|\bmit\b|mpl|mozilla public|psf|python software foundation|\bisc\b|zlib|"
    r"0bsd|cc0|bsl-1\.0|llvm-exception|unlicense|nvidia",
    re.IGNORECASE,
)
DENIED = re.compile(r"(?<!l)gpl|affero|non-?commercial|cc-by-nc|sspl|commons clause", re.IGNORECASE)

#: Packages checked by hand. Each needs a reason.
REVIEWED: dict[str, str] = {
    "cuda-toolkit": "NVIDIA metapackage with no code; pulls NVIDIA runtime wheels (EULA "
    "allows redistribution of the CUDA runtime libraries)",
    "ldap3": "LGPL-3.0, used unmodified as a separate package for the AD sign-in; allowed "
    "by Lior on 13 Dec 2026 (pure Python, so it runs on OpenShift and Windows alike)",
    "httpx2-jsfetch": "BSD-3-Clause (PyPI); installed only in a browser (emscripten), never "
    "on a server, so CI cannot read it; pulled in by httpx2 for the MCP SDK",
    "pywin32": "PSF (PyPI); installed only on Windows, so the Linux CI cannot read it; "
    "pulled in by the MCP SDK",
}


def _licence_text(dist: metadata.Distribution) -> str:
    md = dist.metadata
    parts = [md.get("License-Expression") or "", (md.get("License") or "")[:200]]
    parts += [c for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
    return " | ".join(p for p in parts if p)


def _names(lines: list[str]) -> list[str]:
    out = []
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        out.append(re.split(r"[=<>!~;\[ ]", line, maxsplit=1)[0])
    return out


def main(argv: list[str]) -> int:
    src = sys.stdin if len(argv) < 2 or argv[1] == "-" else open(argv[1])  # noqa: SIM115
    names = _names(src.read().splitlines())
    failures = []
    for name in sorted(set(names), key=str.lower):
        if name.lower() in REVIEWED:
            print(f"reviewed {name}: {REVIEWED[name.lower()]}")
            continue
        try:
            text = _licence_text(metadata.distribution(name))
        except metadata.PackageNotFoundError:
            failures.append(f"{name}: not installed, cannot read its licence")
            continue
        if DENIED.search(text):
            failures.append(f"{name}: denied licence ({text})")
        elif not ALLOWED.search(text):
            failures.append(f"{name}: unknown licence ({text or 'none declared'})")
        else:
            print(f"ok       {name}: {text[:90]}")
    for f in failures:
        print(f"FAIL     {f}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
