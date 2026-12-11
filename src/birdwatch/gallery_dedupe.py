"""Collapse gallery / event-log rows that share the same media files."""

from __future__ import annotations

import re
from typing import Any

TS_RE = re.compile(r"(20\d{6}_\d{6})")

_MEDIA_KEYS = (
    "wav",
    "wav_web",
    "mp3",
    "video",
    "av_mux",
    "still",
    "zoom",
    "zoom_video",
    "zoom_av",
    "zoom_gallery",
    "spectrogram",
    "closeup",
    "closeup_video",
    "closeup_av",
    "closeup_gallery",
)


def _norm_path(p: str | None) -> str | None:
    if not p:
        return None
    s = str(p).replace("\\", "/").strip().lstrip("/")
    if s.startswith("data/"):
        return s
    # detection sidecars sometimes store clips/... relative to data/
    if s.startswith("clips/") or s.startswith("detections/") or s.startswith("recordings/"):
        return "data/" + s
    return s


def media_keys(item: dict[str, Any]) -> set[str]:
    """Stable identity tokens for an event (paths + timestamp)."""
    keys: set[str] = set()
    for k in _MEDIA_KEYS:
        rel = _norm_path(item.get(k))
        if not rel:
            continue
        keys.add(f"path:{rel}")
        # stem without _web / _av / _spec so siblings match
        name = rel.rsplit("/", 1)[-1]
        stem = name
        for suf in ("_web.mp3", "_web.wav", "_spec.png", "_av.mp4", ".mp4", ".wav", ".mp3", ".png", ".jpg"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        # strip trailing review timestamp variants if any
        keys.add(f"stem:{stem}")
        m = TS_RE.search(name)
        if m:
            keys.add(f"ts:{m.group(1)}")
    # start_t bucket (~1s) when paths missing
    st = item.get("start_t")
    if st is not None:
        try:
            keys.add(f"t:{int(float(st))}")
        except (TypeError, ValueError):
            pass
    return keys


def items_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ka, kb = media_keys(a), media_keys(b)
    if not ka or not kb:
        return False
    # Prefer path / stem overlap (same file family). Timestamp-only is weaker.
    strong_a = {k for k in ka if k.startswith("path:") or k.startswith("stem:")}
    strong_b = {k for k in kb if k.startswith("path:") or k.startswith("stem:")}
    if strong_a and strong_b and (strong_a & strong_b):
        return True
    # Same video/av path even if stems differ slightly
    paths_a = {k[5:] for k in ka if k.startswith("path:")}
    paths_b = {k[5:] for k in kb if k.startswith("path:")}
    if paths_a & paths_b:
        return True
    # Same second + both audio-ish with shared ts token
    ts_a = {k for k in ka if k.startswith("ts:")}
    ts_b = {k for k in kb if k.startswith("ts:")}
    if ts_a and ts_b and (ts_a & ts_b):
        # only merge if labels related or one is spectral upgrade of the other
        la = str(a.get("label") or "").lower()
        lb = str(b.get("label") or "").lower()
        if la == lb:
            return True
        # same wav stem family already handled; same-ts different labels stay separate
        # unless they share a video path (handled above)
    return False


def _richness(item: dict[str, Any]) -> tuple:
    """Higher is better when choosing which row to keep."""
    t = str(item.get("type") or "")
    type_score = 3 if t == "av_event" else (2 if item.get("video") or item.get("av_mux") else 1)
    media_n = sum(1 for k in _MEDIA_KEYS if item.get(k))
    conf = float(item.get("confidence") or 0)
    hits = len(item.get("bird_hits") or [])
    # Prefer named birds over spectral in label
    label = str(item.get("label") or "").lower()
    named = 0 if ("spectral" in label or "bird-like" in label or "bird-call" in label) else 1
    created = str(item.get("created") or "")
    return (type_score, named, media_n, conf, hits, created)


def merge_items(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Union fields; keep richer type/label when appropriate."""
    out = dict(base)
    for k, v in extra.items():
        if v is None or v == "" or v == []:
            continue
        if k not in out or out[k] is None or out[k] == "" or out[k] == []:
            out[k] = v
            continue
        if k in _MEDIA_KEYS and not out.get(k):
            out[k] = v
    # Prefer av_event type whenever both halves exist after merge
    if (
        extra.get("type") == "av_event"
        or out.get("type") == "av_event"
        or (
            (out.get("video") or extra.get("video") or out.get("av_mux") or extra.get("av_mux"))
            and (out.get("wav") or extra.get("wav"))
        )
    ):
        if out.get("wav") or extra.get("wav"):
            if out.get("video") or extra.get("video") or out.get("av_mux") or extra.get("av_mux"):
                out["type"] = "av_event"
    # Prefer higher-confidence / named bird label
    if _richness(extra) > _richness(out):
        for k in ("label", "confidence", "bird_hits", "trigger", "created"):
            if extra.get(k) is not None:
                out[k] = extra[k]
    elif not out.get("bird_hits") and extra.get("bird_hits"):
        out["bird_hits"] = extra["bird_hits"]
    # Always take media extras
    for k in _MEDIA_KEYS:
        if extra.get(k) and not out.get(k):
            out[k] = extra[k]
        # Prefer av_mux / wav_web when both set
        if k in ("av_mux", "wav_web", "mp3") and extra.get(k):
            out[k] = extra[k]
    return out


def _normalize_type(item: dict[str, Any]) -> dict[str, Any]:
    """Ensure type matches attached media (audio+video → av_event)."""
    if item.get("wav") and (item.get("video") or item.get("av_mux")):
        item["type"] = "av_event"
    elif item.get("av_mux") and item.get("wav"):
        item["type"] = "av_event"
    return item


def dedupe_items(items: list[dict[str, Any]], *, limit: int | None = None) -> list[dict[str, Any]]:
    """
    Collapse rows that share audio/video files.
    Input may be newest-first; output preserves that order (first-seen wins as base,
    later overlaps merge into earlier richer card).
    """
    if not items:
        return []
    # Work newest-first if created present
    ordered = list(items)
    groups: list[dict[str, Any]] = []
    for it in ordered:
        row = _normalize_type(dict(it))
        merged_into = None
        for i, g in enumerate(groups):
            if items_overlap(g, row):
                groups[i] = _normalize_type(merge_items(g, row))
                # keep better created order (max created)
                if str(row.get("created") or "") > str(groups[i].get("created") or ""):
                    # move to front if newer
                    groups[i]["created"] = row.get("created") or groups[i].get("created")
                merged_into = i
                break
        if merged_into is None:
            groups.append(row)
    # Sort newest first
    groups.sort(key=lambda x: str(x.get("created") or ""), reverse=True)
    if limit is not None:
        return groups[:limit]
    return groups
