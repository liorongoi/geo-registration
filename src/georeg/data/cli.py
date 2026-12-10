"""``georeg-data``: validate, fetch and freeze benchmark dataset manifests.

    georeg-data validate benchmarks/datasets/*.toml
    georeg-data fetch benchmarks/datasets/devbench.toml --root ~/georeg-data
    georeg-data freeze benchmarks/datasets/devbench.toml --root ~/georeg-data --version 1.0.0
    georeg-data stac-search https://earth-search.aws.element84.com/v1 \
        --collection cop-dem-glo-30 --bbox -58.6 -34.7 -58.4 -34.5
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from georeg.connectors.stac import SearchQuery, StacClient
from georeg.data import fetch as fetch_mod
from georeg.data import manifest as mf


def _progress_printer() -> Callable[[str, int], None]:
    lock = threading.Lock()
    totals: dict[str, int] = {}
    step = 256 * 2**20

    def progress(item_id: str, n: int) -> None:
        with lock:
            before = totals.get(item_id, 0)
            totals[item_id] = before + n
            if before // step != totals[item_id] // step:
                print(f"  {item_id}: {totals[item_id] / 2**20:,.0f} MiB", file=sys.stderr)

    return progress


def cmd_validate(args: argparse.Namespace) -> int:
    bad = 0
    for path in args.manifests:
        try:
            m = mf.load(path)
        except (mf.ManifestError, OSError) as exc:
            print(f"FAIL {path}: {exc}", file=sys.stderr)
            bad += 1
            continue
        state = "frozen" if m.frozen else "draft"
        print(f"ok   {path}: {m.name} {m.version} ({state}, {len(m.items)} items)")
    return 1 if bad else 0


def cmd_fetch(args: argparse.Namespace) -> int:
    m = mf.load(args.manifest)
    progress = _progress_printer()
    only = set(args.only) if args.only else None
    results = fetch_mod.fetch_manifest(
        m, args.root, only=only, workers=args.workers, progress=progress, retries=args.retries
    )
    for r in results:
        print(f"{r.status.value:10s} {r.item_id}  {r.size / 2**20:,.1f} MiB  {r.path}")
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    text = args.manifest.read_text(encoding="utf-8")
    m = mf.loads(text)
    if m.frozen and args.version == m.version:
        print("already frozen at this version; give a new --version", file=sys.stderr)
        return 1
    progress = _progress_printer()
    results = fetch_mod.fetch_manifest(
        m, args.root, workers=args.workers, progress=progress, retries=args.retries
    )
    frozen = m.with_checksums({r.item_id: (r.sha256, r.size) for r in results}, args.version)
    frozen.validate()
    header = mf.leading_comments(text)
    args.manifest.write_text(mf.dumps(frozen, header), encoding="utf-8")
    print(f"frozen {frozen.name} {frozen.version}: {len(frozen.items)} items")
    return 0


def cmd_stac_search(args: argparse.Namespace) -> int:
    query = SearchQuery(
        collections=tuple(args.collection or ()),
        bbox=(args.bbox[0], args.bbox[1], args.bbox[2], args.bbox[3]) if args.bbox else None,
        datetime=args.datetime,
        limit=min(args.max_items, 100),
    )
    with StacClient(args.root) as client:
        items = list(client.search(query, max_items=args.max_items))
    out = [
        {
            "id": it.id,
            "collection": it.collection,
            "datetime": it.datetime,
            "bbox": it.bbox,
            "assets": {k: a.href for k, a in it.assets.items()},
        }
        for it in items
    ]
    print(json.dumps(out, indent=2))
    return 0


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="georeg-data", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("validate", help="check manifests")
    sp.add_argument("manifests", nargs="+", type=Path)
    sp.set_defaults(fn=cmd_validate)

    for name, fn, hlp in (
        ("fetch", cmd_fetch, "download and verify a dataset"),
        ("freeze", cmd_freeze, "download, checksum and freeze a manifest in place"),
    ):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("manifest", type=Path)
        sp.add_argument("--root", type=Path, required=True, help="local data directory")
        sp.add_argument("--workers", type=int, default=fetch_mod.DEFAULT_WORKERS)
        sp.add_argument(
            "--retries",
            type=_non_negative_int,
            default=fetch_mod.DEFAULT_RETRIES,
            help="retries in a row without progress after a dropped connection or server error",
        )
        sp.set_defaults(fn=fn)
    sub.choices["fetch"].add_argument("--only", nargs="*", help="item ids to fetch")
    sub.choices["freeze"].add_argument("--version", required=True, help="new version")

    sp = sub.add_parser("stac-search", help="search a STAC API and print items as JSON")
    sp.add_argument("root", help="STAC API root URL")
    sp.add_argument("--collection", action="append")
    sp.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"))
    sp.add_argument("--datetime")
    sp.add_argument("--max-items", type=int, default=50)
    sp.set_defaults(fn=cmd_stac_search)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except (mf.ManifestError, fetch_mod.FetchError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
