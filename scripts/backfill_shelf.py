#!/usr/bin/env python3
"""
Re-classify historical detections as non-birds and shelf them.

- Walks data/detections/**/*.json
- Runs shelf.classify / maybe_shelf_event
- Rewrites JSON with shelved / shelf_reason / seen_on_camera
- Symlinks under data/shelf/nonbirds/<day>/<reason>/
- Optionally re-upserts catalog (birds-only library organize)

Usage:
  cd ~/birdwatch
  .venv/bin/python scripts/backfill_shelf.py
  .venv/bin/python scripts/backfill_shelf.py --limit 200
  .venv/bin/python scripts/backfill_shelf.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from birdwatch.catalog import Catalog  # noqa: E402
from birdwatch.config import load_settings  # noqa: E402
from birdwatch.shelf import classify_nonbird_reason, maybe_shelf_event  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Backfill non-bird shelf for old detections")
    ap.add_argument("--limit", type=int, default=0, help="Max JSON files (0=all)")
    ap.add_argument("--dry-run", action="store_true", help="Classify only, no writes")
    ap.add_argument("--no-catalog", action="store_true", help="Skip catalog re-upsert")
    args = ap.parse_args()

    settings = load_settings()
    det_root = settings.abs(settings.paths.detections)
    paths: list[Path] = []
    for sub in ("audio", "video", "av"):
        d = det_root / sub
        if d.is_dir():
            paths.extend(sorted(d.glob("*.json"), reverse=True))
    if args.limit:
        paths = paths[: args.limit]

    catalog = None if args.no_catalog else Catalog(settings.root)
    shelved_n = 0
    kept_n = 0
    errors = 0

    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as e:
            print(f"skip {p.name}: {e}")
            errors += 1
            continue

        reason = classify_nonbird_reason(meta, settings)
        if not reason:
            kept_n += 1
            # Still ensure seen_on_camera default for vision
            if meta.get("trigger") in ("vision_presence", "night_ir_motion"):
                meta["seen_on_camera"] = True
            if not args.dry_run:
                meta["shelved"] = False
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2, default=str)
                if catalog is not None:
                    try:
                        catalog.upsert_event(meta, organize=True)
                    except Exception as e:
                        print(f"catalog fail {p.name}: {e}")
            continue

        print(f"SHELF {p.name} → {reason}")
        shelved_n += 1
        if args.dry_run:
            continue
        meta = maybe_shelf_event(settings, meta)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)
        if catalog is not None:
            try:
                catalog.upsert_event(meta, organize=False)
            except Exception as e:
                print(f"catalog fail {p.name}: {e}")

    print(
        f"Done: shelved={shelved_n} kept_birds={kept_n} errors={errors} "
        f"dry_run={args.dry_run} files={len(paths)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
