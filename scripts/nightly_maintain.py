#!/usr/bin/env python3
"""
Nightly hygiene for the birdwatch station (safe to re-run).

  1. Backfill seen_on_camera on vision detections
  2. Re-shelf non-birds (symlink + flags)
  3. Rebuild library with canonical species names
  4. Remove broken library symlinks
  5. Vacuum SQLite catalog
  6. Write a short disk report

Run manually:
  cd ~/birdwatch && .venv/bin/python scripts/nightly_maintain.py

Cron / systemd timer ~03:30 local (see scripts/birdwatch-maintain.timer).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PY = ROOT / ".venv" / "bin" / "python"
if not PY.is_file():
    PY = Path(sys.executable)


def _run(script: str, *extra: str) -> int:
    cmd = [str(PY), str(ROOT / "scripts" / script), *extra]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT))
    return int(r.returncode)


def _broken_symlinks(base: Path) -> int:
    n = 0
    if not base.exists():
        return 0
    for p in base.rglob("*"):
        if p.is_symlink() and not p.exists():
            try:
                p.unlink()
                n += 1
            except Exception:
                pass
    return n


def _disk_report() -> dict:
    def du(path: Path) -> int:
        total = 0
        if not path.exists():
            return 0
        if path.is_file():
            return path.stat().st_size
        for root, _dirs, files in os.walk(path):
            for f in files:
                try:
                    total += (Path(root) / f).stat().st_size
                except OSError:
                    pass
        return total

    clips = ROOT / "data" / "clips"
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "clips_bytes": du(clips),
        "clips_audio_bytes": du(clips / "audio"),
        "clips_video_bytes": du(clips / "video"),
        "library_bytes": du(ROOT / "data" / "library"),
        "shelf_bytes": du(ROOT / "data" / "shelf"),
        "catalog_bytes": (ROOT / "data" / "catalog.db").stat().st_size
        if (ROOT / "data" / "catalog.db").is_file()
        else 0,
        "detection_json": sum(
            1 for _ in (ROOT / "data" / "detections").rglob("*.json")
        )
        if (ROOT / "data" / "detections").is_dir()
        else 0,
    }


def _vacuum() -> None:
    db = ROOT / "data" / "catalog.db"
    if not db.is_file():
        return
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("VACUUM")
        conn.execute("PRAGMA optimize")
        conn.commit()
    finally:
        conn.close()
    print("Catalog vacuumed")


def main() -> int:
    ap = argparse.ArgumentParser(description="Birdwatch nightly maintain")
    ap.add_argument("--skip-rebuild", action="store_true")
    ap.add_argument("--skip-shelf", action="store_true")
    ap.add_argument("--skip-seen", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Skip full library rebuild")
    args = ap.parse_args()

    t0 = time.time()
    print(f"=== birdwatch nightly maintain {datetime.now().isoformat(timespec='seconds')} ===")
    rc = 0

    if not args.skip_seen:
        r = _run("backfill_seen.py")
        rc = rc or r

    if not args.skip_shelf:
        r = _run("backfill_shelf.py")
        rc = rc or r

    if not args.skip_rebuild and not args.quick:
        r = _run("rebuild_library.py")
        rc = rc or r
    elif not args.skip_rebuild and args.quick:
        r = _run("backfill_catalog.py", "--no-organize")
        rc = rc or r

    n_broken = _broken_symlinks(ROOT / "data" / "library")
    n_broken += _broken_symlinks(ROOT / "data" / "shelf")
    print(f"Removed {n_broken} broken symlinks")

    try:
        _vacuum()
    except Exception as e:
        print(f"vacuum failed: {e}")
        rc = 1

    report = _disk_report()
    report["broken_symlinks_removed"] = n_broken
    report["elapsed_sec"] = round(time.time() - t0, 1)
    report_dir = ROOT / "data" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    day = datetime.now().strftime("%Y-%m-%d")
    out = report_dir / f"maintain_{day}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    # human summary
    md = report_dir / f"maintain_{day}.md"
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# Maintain report {day}\n\n")
        f.write(f"- elapsed: {report['elapsed_sec']}s\n")
        f.write(f"- clips: {report['clips_bytes'] / 1e9:.2f} GB\n")
        f.write(f"- audio: {report['clips_audio_bytes'] / 1e9:.2f} GB\n")
        f.write(f"- video: {report['clips_video_bytes'] / 1e9:.2f} GB\n")
        f.write(f"- detections: {report['detection_json']}\n")
        f.write(f"- broken symlinks removed: {n_broken}\n")
    print(f"Report → {out}")
    print(f"=== done in {report['elapsed_sec']}s rc={rc} ===")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
