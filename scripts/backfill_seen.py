#!/usr/bin/env python3
"""
Mark historical vision / night-motion detections as seen_on_camera.

Rewrites detection JSON so the dashboard **Seen** tab and filters work after restart.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _is_seen(meta: dict) -> bool:
    if meta.get("seen_on_camera"):
        return True
    trig = str(meta.get("trigger") or "")
    if trig in ("vision_presence", "night_ir_motion"):
        return True
    lab = str(meta.get("label") or "")
    if lab.startswith("bird_sighting") or lab.startswith("night_motion"):
        return True
    if lab in ("bird_sighting", "night_motion"):
        return True
    # Video-only night motion files often lack trigger in very old exports
    if meta.get("video") and not meta.get("wav") and "motion" in lab.lower():
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Backfill seen_on_camera on detections")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    det = ROOT / "data" / "detections"
    paths: list[Path] = []
    for sub in ("video", "av", "audio"):
        d = det / sub
        if d.is_dir():
            paths.extend(sorted(d.glob("*.json")))
    if args.limit:
        paths = paths[: args.limit]

    marked = 0
    already = 0
    skip = 0
    for p in paths:
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            skip += 1
            continue
        if not _is_seen(meta):
            skip += 1
            continue
        if meta.get("seen_on_camera") is True:
            already += 1
            continue
        print(f"SEEN {p.name}  label={meta.get('label')} trigger={meta.get('trigger')}")
        marked += 1
        if args.dry_run:
            continue
        meta["seen_on_camera"] = True
        if not meta.get("trigger"):
            lab = str(meta.get("label") or "")
            if lab.startswith("night_motion"):
                meta["trigger"] = "night_ir_motion"
            elif lab.startswith("bird_sighting"):
                meta["trigger"] = "vision_presence"
        p.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    print(
        f"Done: newly_marked={marked} already={already} other={skip} "
        f"dry_run={args.dry_run} files={len(paths)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
