#!/usr/bin/env python3
"""
Recover / refresh zoom stills for existing bird_sighting clips.

- Finds detections with zoom.jpg and/or zoom.mp4
- Extracts sharp frames from zoom video into a still gallery
- Re-enhances with enhance_zoom_portrait
- Updates detection JSON with zoom_gallery

Usage:
  cd ~/birdwatch
  .venv/bin/python scripts/recover_zoom_gallery.py
  .venv/bin/python scripts/recover_zoom_gallery.py --label bird_sighting_20260809_131629
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from birdwatch.image_enhance import enhance_zoom_portrait  # noqa: E402


def _sharp(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def extract_from_video(vpath: Path, max_frames: int = 24) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, n // max_frames) if n > 0 else 3
    frames: list[np.ndarray] = []
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(fr)
        i += 1
        if len(frames) >= max_frames:
            break
    cap.release()
    return frames


def process_meta(meta_path: Path, *, n_gallery: int = 8, dry_run: bool = False) -> int:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    root = ROOT
    zoom_rel = meta.get("zoom")
    zvid_rel = meta.get("zoom_video")
    label = str(meta.get("label") or "bird")
    created = str(meta.get("created") or "")
    # timestamp from video filename
    ts = ""
    for key in ("video", "zoom", "still"):
        rel = meta.get(key) or ""
        import re

        m = re.search(r"(20\d{6}_\d{6})", str(rel))
        if m:
            ts = m.group(1)
            break
    if not ts:
        ts = created.replace(":", "").replace("-", "").replace("T", "_")[:15]

    candidates: list[np.ndarray] = []
    if zvid_rel:
        vp = root / str(zvid_rel).lstrip("/")
        if not vp.is_file() and str(zvid_rel).startswith("data/"):
            vp = root / zvid_rel
        if vp.is_file():
            candidates.extend(extract_from_video(vp))
    if zoom_rel:
        zp = root / str(zoom_rel).lstrip("/")
        if not zp.is_file() and str(zoom_rel).startswith("data/"):
            zp = root / zoom_rel
        if zp.is_file():
            img = cv2.imread(str(zp))
            if img is not None:
                candidates.append(img)

    if not candidates:
        print(f"skip {meta_path.name}: no zoom media")
        return 0

    scored: list[tuple[float, np.ndarray]] = []
    for fr in candidates:
        try:
            enh = enhance_zoom_portrait(fr)
        except Exception:
            enh = fr
        scored.append((_sharp(enh), enh))
    scored.sort(key=lambda x: -x[0])

    still_dir = root / "data" / "clips" / "stills"
    still_dir.mkdir(parents=True, exist_ok=True)
    gallery: list[str] = []
    for i, (sc, img) in enumerate(scored[:n_gallery]):
        if i == 0:
            name = f"{label}_{ts}_zoom.jpg"
        else:
            name = f"{label}_{ts}_zoom_{i:02d}.jpg"
        out = still_dir / name
        if not dry_run:
            cv2.imwrite(str(out), img, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
        rel = f"data/clips/stills/{name}"
        gallery.append(rel)
        print(f"  {rel}  sharp={sc:.0f}")

    if dry_run:
        return len(gallery)

    meta["zoom"] = gallery[0]
    meta["zoom_gallery"] = gallery
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    # Mirror into sibling av/video json if present
    for sub in ("av", "video"):
        sib = root / "data" / "detections" / sub / meta_path.name
        if sib.is_file() and sib != meta_path:
            try:
                sm = json.loads(sib.read_text(encoding="utf-8"))
                sm["zoom"] = gallery[0]
                sm["zoom_gallery"] = gallery
                if meta.get("zoom_video"):
                    sm["zoom_video"] = meta["zoom_video"]
                sib.write_text(json.dumps(sm, indent=2, default=str), encoding="utf-8")
            except Exception:
                pass
    return len(gallery)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="", help="Substring match on filename")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    det = ROOT / "data" / "detections"
    paths: list[Path] = []
    for sub in ("av", "video"):
        d = det / sub
        if d.is_dir():
            paths.extend(d.glob("*.json"))
    if args.label:
        paths = [p for p in paths if args.label in p.name]
    # prefer av metas
    paths = sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)

    seen_ts: set[str] = set()
    total = 0
    for p in paths:
        import re

        m = re.search(r"(20\d{6}_\d{6})", p.name)
        key = m.group(1) if m else p.name
        if key in seen_ts:
            continue
        meta = json.loads(p.read_text(encoding="utf-8"))
        if not (meta.get("zoom") or meta.get("zoom_video")):
            # only process sightings / bird clips that had zoom tracking
            if "sighting" not in p.name.lower() and "humming" not in p.name.lower():
                continue
        print(f"=== {p.name} ===")
        n = process_meta(p, n_gallery=args.n, dry_run=args.dry_run)
        if n:
            seen_ts.add(key)
            total += n
    print(f"Done: wrote stills for {len(seen_ts)} events, {total} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
