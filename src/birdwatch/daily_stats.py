"""Daily wildlife statistics from events.jsonl + detection JSON files."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def _parse_day(s: str | None) -> date:
    if not s:
        return date.today()
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return date.today()


def _event_day(ev: dict) -> date | None:
    created = ev.get("created") or ""
    try:
        return date.fromisoformat(str(created)[:10])
    except Exception:
        # fall back to timestamp fields
        for k in ("start_t", "end_t"):
            t = ev.get(k)
            if isinstance(t, (int, float)) and t > 1e9:
                try:
                    return datetime.fromtimestamp(t).date()
                except Exception:
                    pass
    return None


def _hour_of(ev: dict) -> int | None:
    created = ev.get("created")
    if created:
        try:
            return datetime.fromisoformat(str(created).replace("Z", "")).hour
        except Exception:
            pass
    t = ev.get("start_t")
    if isinstance(t, (int, float)) and t > 1e9:
        try:
            return datetime.fromtimestamp(t).hour
        except Exception:
            pass
    return None


def load_all_events(root: Path) -> list[dict[str, Any]]:
    """Merge events.jsonl + detection JSON sidecars."""
    events: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _key(ev: dict) -> str:
        return str(
            ev.get("wav")
            or ev.get("video")
            or ev.get("av_mux")
            or ev.get("created")
            or id(ev)
        )

    jsonl = root / "data" / "events.jsonl"
    if jsonl.exists():
        try:
            for line in jsonl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                k = _key(ev)
                if k in seen:
                    continue
                seen.add(k)
                events.append(ev)
        except Exception:
            log.exception("read events.jsonl")

    det_root = root / "data" / "detections"
    if det_root.exists():
        for sub in ("audio", "video", "av"):
            d = det_root / sub
            if not d.is_dir():
                continue
            for p in d.glob("*.json"):
                try:
                    ev = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    continue
                k = _key(ev)
                if k in seen:
                    continue
                seen.add(k)
                events.append(ev)

    return events


def build_daily_summary(root: Path, day: date | None = None) -> dict[str, Any]:
    day = day or date.today()
    events = load_all_events(root)
    day_events = [e for e in events if _event_day(e) == day]

    species: Counter[str] = Counter()
    species_conf: dict[str, list[float]] = defaultdict(list)
    species_first: dict[str, str] = {}
    species_last: dict[str, str] = {}
    hourly = [0] * 24
    hourly_species: list[Counter[str]] = [Counter() for _ in range(24)]

    n_audio = n_video = n_av = n_night = n_day = n_manual = 0
    top_events: list[dict] = []

    for ev in day_events:
        typ = str(ev.get("type") or "")
        if "av" in typ or (ev.get("wav") and ev.get("video")):
            n_av += 1
        elif ev.get("video") and not ev.get("wav"):
            n_video += 1
        elif ev.get("wav"):
            n_audio += 1
        if ev.get("night"):
            n_night += 1
        else:
            n_day += 1
        if str(ev.get("trigger") or "") == "manual" or str(ev.get("label") or "") == "manual":
            n_manual += 1

        hr = _hour_of(ev)
        if hr is not None and 0 <= hr < 24:
            hourly[hr] += 1

        hits = ev.get("bird_hits") or []
        created = str(ev.get("created") or "")
        best_conf = 0.0
        best_sp = None
        for h in hits:
            if not isinstance(h, dict):
                continue
            sp = str(h.get("species") or "").strip()
            if not sp:
                continue
            # skip non-informative labels in species tally unless that's all we have
            conf = float(h.get("confidence") or 0)
            is_birdish = conf > 0 and not any(
                x in sp.lower()
                for x in (
                    "mechanical",
                    "human",
                    "siren",
                    "insect-like",
                    "rumble",
                    "spectral",
                    "bird-like",
                    "yamnet",
                    "tessellana",
                    "sighting",
                    "unknown",
                )
            )
            kind = str(h.get("kind") or "")
            if kind in ("exotic", "insect", "amphibian", "mammal", "human", "mechanical"):
                continue
            if not is_birdish and "bird" not in sp.lower():
                continue
            species[sp] += 1
            species_conf[sp].append(conf)
            if sp not in species_first or created < species_first[sp]:
                species_first[sp] = created
            if sp not in species_last or created > species_last[sp]:
                species_last[sp] = created
            if hr is not None and 0 <= hr < 24:
                hourly_species[hr][sp] += 1
            if conf > best_conf:
                best_conf = conf
                best_sp = sp

        top_events.append(
            {
                "created": created,
                "label": ev.get("label"),
                "type": ev.get("type"),
                "trigger": ev.get("trigger"),
                "night": bool(ev.get("night")),
                "duration_sec": ev.get("duration_sec"),
                "species": best_sp,
                "confidence": best_conf or ev.get("confidence"),
                "wav": ev.get("wav"),
                "video": ev.get("video"),
                "av_mux": ev.get("av_mux"),
                "spectrogram": ev.get("spectrogram"),
            }
        )

    # Sort top events by confidence then time
    top_events.sort(
        key=lambda e: (float(e.get("confidence") or 0), str(e.get("created") or "")),
        reverse=True,
    )

    species_rows = []
    for sp, cnt in species.most_common(50):
        confs = species_conf.get(sp) or [0.0]
        species_rows.append(
            {
                "species": sp,
                "count": cnt,
                "avg_confidence": round(sum(confs) / len(confs), 3),
                "max_confidence": round(max(confs), 3),
                "first_seen": species_first.get(sp),
                "last_seen": species_last.get(sp),
            }
        )

    unique_species = len(
        [
            s
            for s in species
            if "bird-like" not in s.lower() and "spectral" not in s.lower()
        ]
    )
    # count bird-like separately
    birdlike = sum(
        c
        for s, c in species.items()
        if "bird-like" in s.lower() or "spectral" in s.lower()
    )

    return {
        "date": day.isoformat(),
        "generated": datetime.now().isoformat(timespec="seconds"),
        "totals": {
            "events": len(day_events),
            "audio": n_audio,
            "video": n_video,
            "av": n_av,
            "day": n_day,
            "night": n_night,
            "manual": n_manual,
            "species_named": unique_species,
            "birdlike_labels": birdlike,
        },
        "species": species_rows,
        "hourly": [{"hour": h, "count": hourly[h]} for h in range(24)],
        "hourly_top_species": [
            {
                "hour": h,
                "top": hourly_species[h].most_common(3),
            }
            for h in range(24)
            if hourly[h]
        ],
        "top_events": top_events[:40],
        "prev_date": (day - timedelta(days=1)).isoformat(),
        "next_date": (day + timedelta(days=1)).isoformat(),
    }
