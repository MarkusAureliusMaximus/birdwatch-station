#!/usr/bin/env python3
"""
Rebuild data/library/ with canonical species names and curated buckets.

  library/by_species/<Common>/   — birds only (browse)
  library/birds/<Common>/
  library/nonbirds/<kind>/
  library/motion/
  library/review/
  library/by_date/<day>/{birds,nonbirds,motion,review}/...

Does NOT delete clips under data/clips/. Only rewrites symlink trees.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from birdwatch.catalog import Catalog  # noqa: E402
from birdwatch.daily_stats import load_all_events  # noqa: E402
from birdwatch.species_names import canonicalize_pair  # noqa: E402


def _wipe_library(lib: Path, *, dry_run: bool) -> None:
    if not lib.exists():
        return
    for child in list(lib.iterdir()):
        if dry_run:
            print(f"  would remove {child}")
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)
    print(f"Cleared {lib}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild birdwatch library symlinks")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--keep-old",
        action="store_true",
        help="Do not wipe library first (may leave stale folders)",
    )
    args = ap.parse_args()

    lib = ROOT / "data" / "library"
    if not args.keep_old:
        print("Wiping old library tree…")
        _wipe_library(lib, dry_run=args.dry_run)

    if args.dry_run:
        # Show sample canonicalizations
        events = load_all_events(ROOT)[:50]
        print("Sample canonicalize:")
        for ev in events[:15]:
            from birdwatch.catalog import primary_species

            c, s, k, conf = primary_species(ev)
            print(f"  {ev.get('label')!r:40} → {c!r} / {s!r} ({k})")
        return 0

    events = load_all_events(ROOT)
    events.sort(key=lambda e: str(e.get("created") or ""))
    if args.limit:
        events = events[-args.limit :]

    cat = Catalog(ROOT)
    print(f"Rebuilding library from {len(events)} events…")
    n = cat.backfill(events, organize=True)
    overview = cat.stats_overview()

    birds = ROOT / "data" / "library" / "by_species"
    n_bird_dirs = len(list(birds.iterdir())) if birds.is_dir() else 0
    non = ROOT / "data" / "library" / "nonbirds"
    n_nb = len(list(non.iterdir())) if non.is_dir() else 0
    print(
        f"Done: indexed={n} catalog_events={overview['total_events']} "
        f"by_species_dirs={n_bird_dirs} nonbird_dirs={n_nb}"
    )
    # Show top bird folders
    if birds.is_dir():
        tops = sorted(
            [(p.name, len(list(p.iterdir()))) for p in birds.iterdir() if p.is_dir()],
            key=lambda x: -x[1],
        )[:12]
        print("Top bird folders:", tops)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
