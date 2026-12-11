#!/usr/bin/env python3
"""Backfill SQLite catalog + library folders from events.jsonl and detections."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from birdwatch.catalog import Catalog  # noqa: E402
from birdwatch.daily_stats import load_all_events  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Backfill birdwatch catalog DB")
    ap.add_argument(
        "--no-organize",
        action="store_true",
        help="Index DB only (skip library symlinks)",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max events to index (0 = all)",
    )
    args = ap.parse_args()

    cat = Catalog(ROOT)
    events = load_all_events(ROOT)
    # newest last so recompute ends consistent; upsert is idempotent
    events.sort(key=lambda e: str(e.get("created") or ""))
    if args.limit and args.limit > 0:
        events = events[-args.limit :]
    print(f"Indexing {len(events)} events → {cat.db_path}")
    n = cat.backfill(events, organize=not args.no_organize)
    overview = cat.stats_overview()
    print(
        f"Done: indexed={n} total_events={overview['total_events']} "
        f"named_species={overview['named_species']} "
        f"days={overview['days_covered']}"
    )
    print(f"Library: {ROOT / 'data' / 'library'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
