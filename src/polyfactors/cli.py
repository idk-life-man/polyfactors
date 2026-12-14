"""polyfactors command line.

    polyfactors scan -o scan.json              # pull live data and analyze (a few minutes the first time)
    polyfactors report scan.json               # factors, clusters, links, duplicates
    polyfactors map scan.json -o map.html      # interactive correlation map
    polyfactors apply scan.json book.json      # write loadings into a polykelly book
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="polyfactors", description="Correlation structure of Polymarket")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan")
    p.add_argument("--days", type=float, default=90)
    p.add_argument("--bucket", choices=["1h", "6h", "12h", "1d"], default="12h")
    p.add_argument("--events", type=int, default=600, help="top N events by 24h volume")
    p.add_argument("--per-event", type=int, default=3)
    p.add_argument("--fdr", type=float, default=0.05)
    p.add_argument("--min-r", type=float, default=0.15)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("-o", "--out", default="scan.json")
    p = sub.add_parser("report"); p.add_argument("scan")
    p = sub.add_parser("map"); p.add_argument("scan"); p.add_argument("-o", "--out", default="map.html")
    p = sub.add_parser("apply"); p.add_argument("scan"); p.add_argument("book"); p.add_argument("-o", "--out")
    a = ap.parse_args(argv)

    from .report import apply_to_book, format_report

    if a.cmd == "scan":
        from .data import Cache
        from .scan import run_scan

        def progress(i, n):
            if i % 25 == 0 or i == n:
                print(f"\r  histories {i}/{n}", end="", file=sys.stderr, flush=True)

        scan = run_scan(days=a.days, bucket=a.bucket, events=a.events, per_event=a.per_event,
                        fdr=a.fdr, min_abs_r=a.min_r, cache=None if a.no_cache else Cache(), progress=progress)
        print(file=sys.stderr)
        Path(a.out).write_text(json.dumps(scan))
        print(f"wrote {a.out}\n")
        print(format_report(scan))
        return 0
    scan = json.loads(Path(a.scan).read_text())
    if a.cmd == "report":
        print(format_report(scan))
    elif a.cmd == "map":
        from .mapviz import render

        Path(a.out).write_text(render(scan))
        print(f"wrote {a.out}")
    elif a.cmd == "apply":
        book = json.loads(Path(a.book).read_text())
        book, n = apply_to_book(scan, book)
        out = a.out or a.book
        Path(out).write_text(json.dumps(book, indent=2))
        print(f"set factor loadings on {n} events -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
