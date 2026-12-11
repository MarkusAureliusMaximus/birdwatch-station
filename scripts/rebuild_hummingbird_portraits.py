#!/usr/bin/env python3
"""Rebuild high-res hummingbird zoom portraits from existing full-frame stills.

Existing gallery zooms were crushed to 360px then upscaled to 640. Full 1080p
stills are still on disk — crop native + Lanczos to 960.

  cd ~/birdwatch
  .venv/bin/python scripts/rebuild_hummingbird_portraits.py
  .venv/bin/python scripts/rebuild_hummingbird_portraits.py --limit 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from birdwatch.config import load_settings  # noqa: E402
from birdwatch.image_enhance import enhance_hummingbird_portrait  # noqa: E402
from birdwatch.vision import BirdDetector, Detection  # noqa: E402


def _feeder_crop(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    x0, y0, bw, bh = 0.48, 0.04, 0.34, 0.66
    x = int(max(0, x0 * w))
    y = int(max(0, y0 * h))
    tw = int(min(w - x, max(64, bw * w)))
    th = int(min(h - y, max(64, bh * h)))
    return bgr[y : y + th, x : x + tw]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--target", type=int, default=960)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    settings = load_settings()
    detector = BirdDetector(settings)
    still_dir = settings.root / "data" / "clips" / "stills"
    lib = settings.root / "data" / "library" / "hummingbirds"
    sources: list[Path] = []
    for folder in (still_dir, lib):
        if not folder.is_dir():
            continue
        for p in folder.rglob("*.jpg"):
            name = p.name.lower()
            if "_zoom" in name:
                continue
            if "humming" in name or "hummer" in str(p).lower() or "feeder_sip" in name or "bird_sighting" in name:
                sources.append(p)

    # Prefer named hummingbird stills first
    sources.sort(key=lambda p: (0 if "humming" in p.name.lower() else 1, -p.stat().st_mtime))
    seen: set[str] = set()
    uniq: list[Path] = []
    for p in sources:
        if p.name in seen:
            continue
        seen.add(p.name)
        uniq.append(p)
    sources = uniq[: args.limit]
    print(f"stills={len(sources)} model={'yes' if detector._session is not None else 'no'}")

    wrote = 0
    for src in sources:
        img = cv2.imread(str(src))
        if img is None or img.size == 0:
            continue
        h, w = img.shape[:2]
        if max(h, w) < 400:
            continue
        zoom_out = src.with_name(src.stem + "_zoom.jpg")
        # Skip if we already have a large portrait
        if zoom_out.is_file():
            z = cv2.imread(str(zoom_out))
            if z is not None and max(z.shape[:2]) >= args.target - 20:
                continue

        crop = None
        dets: list[Detection] = []
        try:
            dets = detector._detect_yolo_feeders(img) if detector._session is not None else []
        except Exception:
            dets = []
        birds = [d for d in dets if d.label == "bird"]
        if birds:
            best = max(birds, key=lambda d: d.conf * (1.0 / max(1.0, d.w * d.h)))
            crop = detector.zoom_from_frame(img, best, live=False)
        if crop is None or crop.size == 0:
            print(f"  skip {src.name} (no bird box)")
            continue

        portrait = enhance_hummingbird_portrait(crop, target_side=args.target)
        print(
            f"  {src.name} {w}x{h} -> {portrait.shape[1]}x{portrait.shape[0]} "
            f"birds={len(birds)}"
        )
        if args.dry_run:
            continue
        dest = still_dir / (src.stem + "_zoom.jpg")
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), portrait, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
        wrote += 1
    print(f"wrote={wrote}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
