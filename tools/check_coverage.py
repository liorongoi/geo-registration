"""Enforce the coverage rules of SRS NFR-QLT-003.

At least 80% line coverage overall, and at least 95% on the geometry core and the file
parsers. The core paths are listed in ``pyproject.toml`` under
``[tool.georeg.coverage]``, so new core modules are added there, not here.

Usage: ``python tools/check_coverage.py coverage.json``
"""

from __future__ import annotations

import fnmatch
import json
import sys
import tomllib
from pathlib import Path


def main(argv: list[str]) -> int:
    report = json.loads(Path(argv[1] if len(argv) > 1 else "coverage.json").read_text())
    cfg = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["georeg"]["coverage"]
    overall_min = float(cfg["overall_min"])
    core_min = float(cfg["core_min"])
    core_globs: list[str] = cfg["core_paths"]

    total = float(report["totals"]["percent_covered"])
    failures: list[str] = []
    if total < overall_min:
        failures.append(f"overall coverage {total:.2f}% < {overall_min}%")

    core_stmts = core_hit = 0
    for name, data in report["files"].items():
        path = name.replace("\\", "/")
        if not any(fnmatch.fnmatch(path, g) for g in core_globs):
            continue
        s = data["summary"]
        core_stmts += s["num_statements"] + s.get("num_branches", 0)
        core_hit += s["covered_lines"] + s.get("covered_branches", 0)
        pct = float(s["percent_covered"])
        if pct < core_min:
            failures.append(f"core file {path}: {pct:.2f}% < {core_min}%")

    core_pct = 100.0 * core_hit / core_stmts if core_stmts else 100.0
    print(f"overall {total:.2f}% (min {overall_min}%)")
    print(f"core    {core_pct:.2f}% (min {core_min}% per file, {core_stmts} statements+branches)")
    for f in failures:
        print(f"FAIL {f}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
