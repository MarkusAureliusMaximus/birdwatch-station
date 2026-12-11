"""
Shelf non-bird captures out of the main bird dashboard.

Files stay on disk under data/shelf/nonbirds/… (symlinks + optional copy of meta).
YAMNet + label lexicon classify human / vehicle / bell / mechanical sounds.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from birdwatch.bird_audio import _label_nonbird
from birdwatch.config import Settings

log = logging.getLogger(__name__)

_SAFE = re.compile(r"[^A-Za-z0-9._+\-]+")


def _safe(s: str, n: int = 48) -> str:
    return (_SAFE.sub("_", (s or "unknown").strip()).strip("._") or "unknown")[:n]


def _abs(settings: Settings, rel: str | None) -> Path | None:
    if not rel:
        return None
    rel = str(rel).replace("\\", "/").lstrip("/")
    p = settings.root / rel if not rel.startswith("/") else Path(rel)
    if not p.is_file() and rel.startswith("data/"):
        p = settings.root / rel
    return p if p.is_file() else None


_yamnet_shelf: Any = None


def _get_yamnet(settings: Settings):
    """Process-wide YAMNet for shelf (avoid reloading TFLite every event)."""
    global _yamnet_shelf
    if _yamnet_shelf is not None:
        return _yamnet_shelf
    try:
        from birdwatch.sound_scene import YamnetSceneClassifier

        models = settings.abs(settings.paths.models)
        sc = YamnetSceneClassifier(
            model_path=models / "yamnet.tflite",
            class_map_path=models / "yamnet_class_map.csv",
        )
        _yamnet_shelf = sc
        return sc
    except Exception:
        return None


def _has_strong_bird(hits: list) -> bool:
    """True if a named avian ID outranks non-bird tags."""
    best_bird = 0.0
    best_nb = 0.0
    for h in hits:
        if not isinstance(h, dict):
            continue
        sp = str(h.get("species") or "")
        sci = str(h.get("scientific") or "")
        conf = float(h.get("confidence") or 0)
        kind = str(h.get("kind") or "")
        low = sp.lower()
        if any(x in low for x in ("spectral", "bird-like", "bird-call", "yamnet", "heuristic")):
            continue
        nb, _ = _label_nonbird(sp, sci)
        if nb or kind in ("human", "mechanical", "mammal", "other"):
            best_nb = max(best_nb, conf)
        elif conf >= 0.25:
            best_bird = max(best_bird, conf)
    return best_bird > 0 and best_bird >= best_nb * 0.85


def classify_nonbird_reason(meta: dict[str, Any], settings: Settings) -> str | None:
    """
    Return shelf reason string if this event should leave the bird gallery.
    None = keep on bird dashboard.
    """
    label = str(meta.get("label") or "")
    low = label.lower()
    # Camera-confirmed bird sightings stay on bird dashboard (even if audio is noisy)
    if meta.get("trigger") in (
        "vision_presence",
        "night_ir_motion",
        "closeup_presence",
    ) or (
        meta.get("seen_on_camera")
        and str(meta.get("label", "")).startswith(("bird_sighting", "closeup_sighting"))
    ):
        return None

    hits = meta.get("bird_hits") or []
    if not isinstance(hits, list):
        hits = []

    # Named species beats a weaker non-bird tag (e.g. Great Horned Owl + cough)
    if _has_strong_bird(hits):
        return None

    for h in hits:
        if not isinstance(h, dict):
            continue
        sp = str(h.get("species") or "")
        sci = str(h.get("scientific") or "")
        kind = str(h.get("kind") or "")
        nb, nb_kind = _label_nonbird(sp, sci)
        # Only shelf on confirmed non-bird names — not on stale kind= tags alone
        if nb:
            return f"{nb_kind}:{sp}"
        if kind in ("human", "mechanical", "mammal") and not _has_strong_bird([h]):
            # kind says non-bird but name might be a bird (kind mislabeled) — recheck name
            if _label_nonbird(sp, sci)[0]:
                return f"{kind}:{sp}"
        # YAMNet tags already named on the species string
        if "yamnet" in sp.lower() and any(
            x in sp.lower()
            for x in (
                "speech",
                "siren",
                "alarm",
                "engine",
                "vehicle",
                "dog",
                "bark",
                "music",
                "bell",
                "chime",
            )
        ):
            return f"yamnet:{sp}"

    # Label-based (strip bird_/night_ prefixes)
    label_core = re.sub(r"^(bird_|night_)", "", label).replace("_", " ")
    nb, kind = _label_nonbird(label_core)
    if nb:
        return f"{kind}:{label}"

    # Keywords in label (token-ish)
    for frag, reason in (
        ("human", "human"),
        ("engine", "mechanical"),
        ("transport", "mechanical"),
        ("metro", "mechanical"),
        ("chime", "mechanical"),
        ("tools", "mechanical"),
        ("rumble", "mechanical"),
        ("cough", "human"),
        ("fireworks", "mechanical"),
        ("speech", "human"),
    ):
        if frag in low and "owl" not in low and "bird" not in low.replace("bird-like", ""):
            # avoid shelving bird_* labels solely on weak fragments
            if label.startswith("bird_") and frag in ("rumble",):
                continue
            return f"{reason}:{label}"

    # Optional: run YAMNet on the clip wav — only if no named bird hits
    named_birdish = any(
        isinstance(h, dict)
        and float(h.get("confidence") or 0) >= 0.35
        and not _label_nonbird(str(h.get("species") or ""), str(h.get("scientific") or ""))[0]
        and not any(
            x in str(h.get("species") or "").lower()
            for x in ("spectral", "bird-like", "yamnet", "heuristic")
        )
        for h in hits
    )
    if named_birdish:
        return None

    if getattr(settings.audio_events, "yamnet_enabled", True):
        wav = _abs(settings, meta.get("wav"))
        if wav is not None:
            try:
                sc = _get_yamnet(settings)
                if sc is not None and sc.available:
                    data, sr = sf.read(str(wav), dtype="float32")
                    mono = data.mean(axis=1) if data.ndim > 1 else data
                    n = min(len(mono), int(sr * 3))
                    if len(mono) > n:
                        mid = len(mono) // 2
                        mono = mono[mid - n // 2 : mid + n // 2]
                    reject, scene = sc.day_should_reject(
                        mono, int(sr), thr=0.32
                    )
                    if reject and scene:
                        top = scene[0]
                        # Generic "Animal" alone is too vague for night wildlife
                        if top.label.lower() in ("animal", "wild animals", "domestic animals, pets"):
                            return None
                        return f"yamnet:{top.label}:{top.confidence:.2f}"
            except Exception:
                log.debug("yamnet shelf classify failed", exc_info=True)

    return None


def maybe_shelf_event(settings: Settings, meta: dict[str, Any]) -> dict[str, Any]:
    """
    If non-bird, symlink media into data/shelf/nonbirds/<day>/<reason>/
    and flag meta so gallery can hide it from the bird feed.
    """
    reason = classify_nonbird_reason(meta, settings)
    if not reason:
        meta["shelved"] = False
        return meta

    day = (meta.get("created") or datetime.now().isoformat())[:10]
    shelf_root = settings.root / "data" / "shelf" / "nonbirds" / day / _safe(reason, 40)
    shelf_root.mkdir(parents=True, exist_ok=True)

    linked = []
    for key in (
        "wav",
        "wav_web",
        "mp3",
        "spectrogram",
        "video",
        "av_mux",
        "still",
        "zoom",
    ):
        rel = meta.get(key)
        src = _abs(settings, rel)
        if src is None:
            continue
        dest = shelf_root / src.name
        try:
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            os.symlink(src.resolve(), dest)
            linked.append(src.name)
        except Exception:
            log.debug("symlink shelf failed %s", src)

    meta["shelved"] = True
    meta["shelf_reason"] = reason
    meta["shelf_dir"] = str(shelf_root.relative_to(settings.root)).replace("\\", "/")
    # Write sidecar for automation / later review
    try:
        side = shelf_root / f"{_safe(str(meta.get('label')), 40)}_meta.json"
        with open(side, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)
    except Exception:
        pass
    log.info(
        "Shelved non-bird %s → %s (%s files)",
        meta.get("label"),
        meta["shelf_dir"],
        len(linked),
    )
    return meta
