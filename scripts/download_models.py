#!/usr/bin/env python3
"""
Download CPU-friendly models into models/ for fully offline inference.

All downloads are one-time model weights only. Runtime inference uses
onnxruntime CPUExecutionProvider only — no cloud / Azure / network calls.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

# (filename, url, min_bytes)
# HuggingFace resolve URLs serve the actual LFS blob for offline install.
CANDIDATES = [
    (
        "yolov8n.onnx",
        "https://huggingface.co/cabelo/yolov8/resolve/main/yolov8n.onnx",
        1_000_000,
    ),
    # Google AudioSet YAMNet — dog/door/speech scene gate
    (
        "yamnet.tflite",
        "https://storage.googleapis.com/audioset/yamnet.tflite",
        1_000_000,
    ),
    (
        "yamnet_class_map.csv",
        "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv",
        5_000,
    ),
    # BirdNET GLOBAL 6K v2.4 ONNX (local, ~64 MB) + labels
    (
        "birdnet.onnx",
        "https://huggingface.co/justinchuby/BirdNET-onnx/resolve/main/birdnet.onnx",
        30_000_000,
    ),
    (
        "birdnet_labels.txt",
        "https://huggingface.co/justinchuby/BirdNET-onnx/resolve/main/BirdNET_GLOBAL_6K_V2.4_Labels.txt",
        50_000,
    ),
    # Optional range meta-model (lat/lon species list) — local only
    (
        "birdnet_data_model.onnx",
        "https://huggingface.co/justinchuby/BirdNET-onnx/resolve/main/birdnet_data_model.onnx",
        1_000_000,
    ),
    # Google Perch v2 ONNX (optimized, ~390 MB) + taxonomy labels
    (
        "perch_v2.onnx",
        "https://huggingface.co/justinchuby/Perch-onnx/resolve/main/perch_v2_no_dft.onnx",
        100_000_000,
    ),
    (
        "perch_labels.csv",
        "https://huggingface.co/cgeorgiaw/Perch/resolve/main/assets/labels.csv",
        50_000,
    ),
]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "birdwatch-local-install/1.0"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def main() -> int:
    ok = True
    print(f"Models dir: {MODELS}")
    print("All models run offline with ONNX Runtime CPU only (no cloud inference).\n")
    for name, url, min_b in CANDIDATES:
        dest = MODELS / name
        if dest.exists() and dest.stat().st_size >= min_b:
            print(f"already have {dest.name} ({dest.stat().st_size // 1024} KB)")
            continue
        print(f"Downloading {name} ...")
        try:
            _download(url, dest)
            size = dest.stat().st_size
            print(f"  -> {dest.name} ({size // 1024} KB)")
            if size < min_b:
                print(f"  WARN: smaller than expected ({min_b})", file=sys.stderr)
                ok = False
        except Exception as e:
            print(f"  FAILED: {e}", file=sys.stderr)
            ok = False
            # optional models can fail without aborting the rest
            if name in ("birdnet_data_model.onnx", "perch_v2.onnx", "perch_labels.csv"):
                print("  (optional — continuing)")
    print()
    if ok:
        print("All models ready. Inference is local-only (CPUExecutionProvider).")
        return 0
    print(
        "Some optional models failed. Core YOLO / YAMNet / BirdNET still usable.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
