"""
Local SQLite catalog for bird events, species stats, and media library.

Indexes every capture for search, daily reports, and learning labels.
Organizes clips into data/library/by_species and by_date via symlinks
(no duplicate storage of the multi-GB clip archive).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_SAFE = re.compile(r"[^A-Za-z0-9._+\-]+")
_TS = re.compile(r"(20\d{6}_\d{6})")
_SYSTEM_LABELS = {
    "motion",
    "manual",
    "bird",
    "blip",
    "night_blip",
    "day_sound",
    "day_bird",
    "unknown",
    "sighting",
    "unknown sound",
    "sounds",
    "wing buzz",
}

_NEW_EVENT_COLS = (
    ("mic", "TEXT"),
    ("taxa", "TEXT"),
    ("review_status", "TEXT"),
    ("seen_on_camera", "INTEGER DEFAULT 0"),
    ("band", "TEXT"),
    ("shelved", "INTEGER DEFAULT 0"),
    ("zoom", "TEXT"),
    ("closeup", "TEXT"),
    ("closeup_gallery", "TEXT"),
    ("closeup_video", "TEXT"),
)

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  uid TEXT NOT NULL UNIQUE,
  created TEXT,
  day TEXT NOT NULL,
  hour INTEGER,
  type TEXT,
  label TEXT,
  trigger TEXT,
  night INTEGER DEFAULT 0,
  duration_sec REAL,
  peak_rms REAL,
  confidence REAL,
  species TEXT,
  scientific TEXT,
  kind TEXT,
  bird_hits_json TEXT,
  wav TEXT,
  wav_web TEXT,
  mp3 TEXT,
  video TEXT,
  av_mux TEXT,
  spectrogram TEXT,
  still TEXT,
  lib_species_dir TEXT,
  lib_date_dir TEXT,
  updated_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_day ON events(day);
CREATE INDEX IF NOT EXISTS idx_events_species ON events(species);
CREATE INDEX IF NOT EXISTS idx_events_created ON events(created);
CREATE INDEX IF NOT EXISTS idx_events_label ON events(label);

CREATE TABLE IF NOT EXISTS species (
  name TEXT PRIMARY KEY,
  scientific TEXT,
  first_seen TEXT,
  last_seen TEXT,
  total_count INTEGER DEFAULT 0,
  max_confidence REAL DEFAULT 0,
  is_spectral INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS species_day (
  day TEXT NOT NULL,
  species TEXT NOT NULL,
  scientific TEXT,
  count INTEGER DEFAULT 0,
  max_conf REAL DEFAULT 0,
  day_count INTEGER DEFAULT 0,
  night_count INTEGER DEFAULT 0,
  PRIMARY KEY (day, species)
);

CREATE TABLE IF NOT EXISTS media (
  path TEXT PRIMARY KEY,
  event_uid TEXT,
  kind TEXT,
  bytes INTEGER,
  exists_flag INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT
);
"""


def _safe_name(s: str, *, max_len: int = 48) -> str:
    s = (s or "unknown").strip()
    s = _SAFE.sub("_", s).strip("._") or "unknown"
    return s[:max_len]


def event_uid(item: dict[str, Any]) -> str:
    """Stable id from primary media path or content hash."""
    for k in ("wav", "av_mux", "video", "still"):
        p = item.get(k)
        if p:
            return hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:20]
    blob = json.dumps(
        {
            "c": item.get("created"),
            "l": item.get("label"),
            "t": item.get("start_t"),
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:20]


def primary_species(item: dict[str, Any]) -> tuple[str, str, str, float]:
    """
    Return (common, scientific, kind, confidence).
    Prefers named BirdNET hits over spectral labels; canonicalizes common names
    so ``Sitta canadensis`` and ``Red-breasted Nuthatch`` share one folder.
    """
    from birdwatch.species_names import canonicalize_pair, is_system_label

    hits = item.get("bird_hits") or []
    best_named: dict | None = None
    best_any: dict | None = None
    for h in hits:
        if not isinstance(h, dict):
            continue
        sp = str(h.get("species") or "").strip()
        if not sp:
            continue
        conf = float(h.get("confidence") or 0)
        low = sp.lower()
        is_spec = any(
            x in low
            for x in ("spectral", "bird-like", "bird-call", "yamnet", "mechanical")
        )
        is_bird = h.get("is_bird", True)
        if best_any is None or conf > float(best_any.get("confidence") or 0):
            best_any = h
        if is_bird and not is_spec:
            if best_named is None or conf > float(best_named.get("confidence") or 0):
                best_named = h
    pick = best_named or best_any
    if pick:
        sp = str(pick.get("species") or "unknown")
        sci = str(pick.get("scientific") or "")
        kind = str(pick.get("kind") or "bird")
        conf = float(pick.get("confidence") or item.get("confidence") or 0)
        common, sci_c = canonicalize_pair(sp, sci)
        return common, sci_c, kind, conf
    # Fall back to label
    label = str(item.get("label") or "unknown")
    if label.startswith("bird_"):
        label = label[5:].replace("_", " ")
    elif label.startswith("night_"):
        label = label[6:].replace("_", " ")
    conf = float(item.get("confidence") or 0)
    if is_system_label(label):
        return label or "unknown", "", "unknown", conf
    common, sci_c = canonicalize_pair(label, "")
    return common, sci_c, "unknown", conf


def _day_hour(item: dict[str, Any]) -> tuple[str, int | None]:
    created = item.get("created")
    if created:
        try:
            dt = datetime.fromisoformat(str(created).replace("Z", ""))
            return dt.date().isoformat(), dt.hour
        except Exception:
            pass
    t = item.get("start_t")
    if isinstance(t, (int, float)) and t > 1e9:
        try:
            dt = datetime.fromtimestamp(t)
            return dt.date().isoformat(), dt.hour
        except Exception:
            pass
    return date.today().isoformat(), None


class Catalog:
    """Thread-safe SQLite catalog + library organizer."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.db_path = self.root / "data" / "catalog.db"
        self.lib_root = self.root / "data" / "library"
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(SCHEMA)
                self._migrate(conn)
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
                    ("schema_version", "2"),
                )
                conn.commit()
            finally:
                conn.close()
        log.info("Catalog ready at %s", self.db_path)

    def _migrate(self, conn: sqlite3.Connection) -> None:
        cols = {
            r[1]
            for r in conn.execute("PRAGMA table_info(events)").fetchall()
        }
        for name, decl in _NEW_EVENT_COLS:
            if name not in cols:
                conn.execute(f"ALTER TABLE events ADD COLUMN {name} {decl}")
                log.info("Catalog migrated: added events.%s", name)

    def upsert_event(self, item: dict[str, Any], *, organize: bool = True) -> str:
        """Insert or update an event; optionally place library symlinks."""
        uid = event_uid(item)
        species, scientific, kind, conf = primary_species(item)
        day, hour = _day_hour(item)
        night = 1 if item.get("night") else 0
        now = datetime.now().isoformat(timespec="seconds")
        hits_json = json.dumps(item.get("bird_hits") or [], default=str)

        lib_sp = lib_dt = None
        # Place into birds / nonbirds / motion / review (canonical common names)
        from birdwatch.species_names import library_bucket

        bucket, folder, common = library_bucket(
            species,
            scientific,
            kind=kind,
            shelved=bool(item.get("shelved")),
            label=str(item.get("label") or ""),
        )
        # Store canonical common name in catalog
        species = common
        if organize and bucket != "skip":
            try:
                lib_sp, lib_dt = self._organize_media(
                    item, species, day, bucket=bucket, folder=folder
                )
            except Exception:
                log.exception("library organize failed for %s", uid)

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO events (
                      uid, created, day, hour, type, label, trigger, night,
                      duration_sec, peak_rms, confidence, species, scientific, kind,
                      bird_hits_json, wav, wav_web, mp3, video, av_mux, spectrogram,
                      still, lib_species_dir, lib_date_dir, updated_at,
                      mic, taxa, review_status, seen_on_camera, band, shelved, zoom,
                      closeup, closeup_gallery, closeup_video
                    ) VALUES (
                      :uid, :created, :day, :hour, :type, :label, :trigger, :night,
                      :duration_sec, :peak_rms, :confidence, :species, :scientific, :kind,
                      :bird_hits_json, :wav, :wav_web, :mp3, :video, :av_mux, :spectrogram,
                      :still, :lib_species_dir, :lib_date_dir, :updated_at,
                      :mic, :taxa, :review_status, :seen_on_camera, :band, :shelved, :zoom,
                      :closeup, :closeup_gallery, :closeup_video
                    )
                    ON CONFLICT(uid) DO UPDATE SET
                      created=excluded.created,
                      day=excluded.day,
                      hour=excluded.hour,
                      type=excluded.type,
                      label=excluded.label,
                      trigger=excluded.trigger,
                      night=excluded.night,
                      duration_sec=excluded.duration_sec,
                      peak_rms=excluded.peak_rms,
                      confidence=excluded.confidence,
                      species=excluded.species,
                      scientific=excluded.scientific,
                      kind=excluded.kind,
                      bird_hits_json=excluded.bird_hits_json,
                      wav=COALESCE(excluded.wav, events.wav),
                      wav_web=COALESCE(excluded.wav_web, events.wav_web),
                      mp3=COALESCE(excluded.mp3, events.mp3),
                      video=COALESCE(excluded.video, events.video),
                      av_mux=COALESCE(excluded.av_mux, events.av_mux),
                      spectrogram=COALESCE(excluded.spectrogram, events.spectrogram),
                      still=COALESCE(excluded.still, events.still),
                      zoom=COALESCE(excluded.zoom, events.zoom),
                      closeup=COALESCE(excluded.closeup, events.closeup),
                      closeup_gallery=COALESCE(excluded.closeup_gallery, events.closeup_gallery),
                      closeup_video=COALESCE(excluded.closeup_video, events.closeup_video),
                      lib_species_dir=COALESCE(excluded.lib_species_dir, events.lib_species_dir),
                      lib_date_dir=COALESCE(excluded.lib_date_dir, events.lib_date_dir),
                      updated_at=excluded.updated_at,
                      mic=COALESCE(excluded.mic, events.mic),
                      taxa=COALESCE(excluded.taxa, events.taxa),
                      review_status=COALESCE(excluded.review_status, events.review_status),
                      seen_on_camera=MAX(excluded.seen_on_camera, events.seen_on_camera),
                      band=COALESCE(excluded.band, events.band),
                      shelved=MAX(excluded.shelved, events.shelved)
                    """,
                    {
                        "uid": uid,
                        "created": item.get("created") or now,
                        "day": day,
                        "hour": hour,
                        "type": item.get("type"),
                        "label": item.get("label"),
                        "trigger": item.get("trigger"),
                        "night": night,
                        "duration_sec": item.get("duration_sec"),
                        "peak_rms": item.get("peak_rms"),
                        "confidence": conf if conf else item.get("confidence"),
                        "species": species,
                        "scientific": scientific,
                        "kind": kind,
                        "bird_hits_json": hits_json,
                        "wav": item.get("wav"),
                        "wav_web": item.get("wav_web"),
                        "mp3": item.get("mp3"),
                        "video": item.get("video"),
                        "av_mux": item.get("av_mux"),
                        "spectrogram": item.get("spectrogram"),
                        "still": item.get("still"),
                        "zoom": item.get("zoom"),
                        "lib_species_dir": lib_sp,
                        "lib_date_dir": lib_dt,
                        "updated_at": now,
                        "mic": item.get("mic"),
                        "taxa": item.get("taxa") or kind,
                        "review_status": item.get("review_status")
                        or (
                            "exotic"
                            if bucket == "review" and "exotic" in (folder or "")
                            else ("quarantine" if kind in ("unknown",) else None)
                        ),
                        "seen_on_camera": 1 if item.get("seen_on_camera") else 0,
                        "band": item.get("band"),
                        "shelved": 1 if item.get("shelved") else 0,
                        "closeup": item.get("closeup"),
                        "closeup_gallery": json.dumps(
                            item.get("closeup_gallery") or [], default=str
                        )
                        if item.get("closeup_gallery")
                        else None,
                        "closeup_video": item.get("closeup_video")
                        or item.get("closeup_av"),
                    },
                )
                self._index_media(conn, uid, item)
                taxa = str(item.get("taxa") or kind or "")
                if taxa not in ("exotic", "unknown", "human", "mechanical") and species.lower() not in _SYSTEM_LABELS:
                    self._recompute_species(conn, species, scientific)
                    self._recompute_species_day(conn, day, species, scientific)
                conn.commit()
            finally:
                conn.close()
        return uid

    def _index_media(
        self, conn: sqlite3.Connection, uid: str, item: dict[str, Any]
    ) -> None:
        for kind, key in (
            ("wav", "wav"),
            ("wav_web", "wav_web"),
            ("mp3", "mp3"),
            ("video", "video"),
            ("av_mux", "av_mux"),
            ("spectrogram", "spectrogram"),
            ("still", "still"),
            ("zoom", "zoom"),
            ("closeup", "closeup"),
            ("closeup_video", "closeup_video"),
        ):
            rel = item.get(key)
            if not rel:
                continue
            abs_p = self._abs(rel)
            size = abs_p.stat().st_size if abs_p.is_file() else 0
            conn.execute(
                """
                INSERT INTO media(path, event_uid, kind, bytes, exists_flag)
                VALUES(?,?,?,?,?)
                ON CONFLICT(path) DO UPDATE SET
                  event_uid=excluded.event_uid,
                  kind=excluded.kind,
                  bytes=excluded.bytes,
                  exists_flag=excluded.exists_flag
                """,
                (str(rel), uid, kind, size, 1 if size else 0),
            )

    def _recompute_species(
        self, conn: sqlite3.Connection, species: str, scientific: str
    ) -> None:
        if not species:
            return
        low = species.lower()
        if (
            low in _SYSTEM_LABELS
            or low.startswith("night_")
            or low.startswith("day_")
            or "exotic" in low
            or "spectral" in low
        ):
            return
        row = conn.execute(
            """
            SELECT COUNT(*) AS c, MAX(confidence) AS mx,
                   MIN(created) AS first_seen, MAX(created) AS last_seen
            FROM events WHERE species = ?
            """,
            (species,),
        ).fetchone()
        low = species.lower()
        is_spec = 1 if (
            any(x in low for x in ("spectral", "bird-like", "bird-call", "yamnet", "heuristic"))
            or low in _SYSTEM_LABELS
            or low.startswith("night_")
            or low.startswith("day_")
        ) else 0
        conn.execute(
            """
            INSERT INTO species(name, scientific, first_seen, last_seen, total_count, max_confidence, is_spectral)
            VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(name) DO UPDATE SET
              scientific=COALESCE(excluded.scientific, species.scientific),
              first_seen=excluded.first_seen,
              last_seen=excluded.last_seen,
              total_count=excluded.total_count,
              max_confidence=excluded.max_confidence,
              is_spectral=excluded.is_spectral
            """,
            (
                species,
                scientific,
                row["first_seen"],
                row["last_seen"],
                int(row["c"] or 0),
                float(row["mx"] or 0),
                is_spec,
            ),
        )

    def _recompute_species_day(
        self,
        conn: sqlite3.Connection,
        day: str,
        species: str,
        scientific: str,
    ) -> None:
        if not species or not day:
            return
        low = species.lower()
        if low in _SYSTEM_LABELS or "exotic" in low or "spectral" in low:
            return
        row = conn.execute(
            """
            SELECT COUNT(*) AS c, MAX(confidence) AS mx,
                   SUM(CASE WHEN night=0 THEN 1 ELSE 0 END) AS day_c,
                   SUM(CASE WHEN night=1 THEN 1 ELSE 0 END) AS night_c
            FROM events WHERE day = ? AND species = ?
            """,
            (day, species),
        ).fetchone()
        conn.execute(
            """
            INSERT INTO species_day(day, species, scientific, count, max_conf, day_count, night_count)
            VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(day, species) DO UPDATE SET
              scientific=excluded.scientific,
              count=excluded.count,
              max_conf=excluded.max_conf,
              day_count=excluded.day_count,
              night_count=excluded.night_count
            """,
            (
                day,
                species,
                scientific,
                int(row["c"] or 0),
                float(row["mx"] or 0),
                int(row["day_c"] or 0),
                int(row["night_c"] or 0),
            ),
        )

    def _abs(self, rel: str) -> Path:
        rel = str(rel).replace("\\", "/").lstrip("/")
        if rel.startswith("data/"):
            return self.root / rel
        return self.root / "data" / rel

    def _link(self, src: Path, dest: Path) -> None:
        if not src.is_file():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            try:
                if dest.resolve() == src.resolve():
                    return
                dest.unlink()
            except Exception:
                return
        try:
            os.symlink(src, dest)
        except OSError:
            # Fallback copy only for tiny files
            if src.stat().st_size < 2_000_000:
                shutil.copy2(src, dest)

    def _organize_media(
        self,
        item: dict[str, Any],
        species: str,
        day: str,
        *,
        bucket: str = "birds",
        folder: str | None = None,
    ) -> tuple[str, str]:
        """
        Symlink media under curated library layout:

          library/by_species/<Canonical_Common>/     # birds only (compat)
          library/birds/<Canonical_Common>/
          library/nonbirds/<kind>/
          library/motion/
          library/review/<label>/
          library/by_date/<day>/<same folder>/
        """
        from birdwatch.species_names import folder_name

        sp = folder or folder_name(species)
        day_safe = day or date.today().isoformat()
        # Birds: flat by_species (legacy browse) + birds/ tree
        if bucket == "birds":
            primary = self.lib_root / "by_species" / sp
            alt = self.lib_root / "birds" / sp
            dt_dir = self.lib_root / "by_date" / day_safe / "birds" / sp
        elif bucket == "wildlife":
            primary = self.lib_root / "wildlife" / sp
            alt = None
            dt_dir = self.lib_root / "by_date" / day_safe / "wildlife" / sp
        elif bucket == "hummingbirds":
            primary = self.lib_root / "hummingbirds" / sp
            alt = None
            dt_dir = self.lib_root / "by_date" / day_safe / "hummingbirds" / sp
        elif bucket == "nonbirds":
            primary = self.lib_root / "nonbirds" / sp
            alt = None
            dt_dir = self.lib_root / "by_date" / day_safe / "nonbirds" / sp
        elif bucket == "motion":
            primary = self.lib_root / "motion"
            alt = None
            dt_dir = self.lib_root / "by_date" / day_safe / "motion"
        else:  # review / uncertain / exotic
            primary = self.lib_root / "review" / sp
            alt = None
            dt_dir = self.lib_root / "by_date" / day_safe / "review" / sp

        rel_keys = [
            "wav",
            "wav_web",
            "mp3",
            "video",
            "av_mux",
            "spectrogram",
            "still",
            "zoom",
            "closeup",
            "closeup_video",
        ]
        extra: list[str] = []
        gal = item.get("zoom_gallery")
        if isinstance(gal, (list, tuple)):
            extra.extend(str(p) for p in gal if p)
        cgal = item.get("closeup_gallery")
        if isinstance(cgal, (list, tuple)):
            extra.extend(str(p) for p in cgal if p)
        for rel_key in rel_keys:
            rel = item.get(rel_key)
            if rel:
                extra.append(str(rel))
        seen: set[str] = set()
        for rel in extra:
            if not rel or rel in seen:
                continue
            seen.add(rel)
            src = self._abs(rel)
            if not src.is_file():
                continue
            name = src.name
            self._link(src, primary / name)
            if alt is not None:
                self._link(src, alt / name)
            self._link(src, dt_dir / name)
            if rel.endswith("_spec.png") or "spectrogram" in rel or name.endswith("_spec.png"):
                spec_dir = self.lib_root / "spectrograms" / sp
                spec_day = self.lib_root / "spectrograms" / "by_date" / day_safe
                self._link(src, spec_dir / name)
                self._link(src, spec_day / name)
        try:
            sp_rel = str(primary.relative_to(self.root))
            dt_rel = str(dt_dir.relative_to(self.root))
        except Exception:
            sp_rel = str(primary)
            dt_rel = str(dt_dir)
        return sp_rel, dt_rel

    def backfill(self, events: list[dict[str, Any]], *, organize: bool = True) -> int:
        n = 0
        for ev in events:
            try:
                self.upsert_event(ev, organize=organize)
                n += 1
            except Exception:
                log.exception("backfill event failed")
        log.info("Catalog backfill: %d events", n)
        return n

    # ---- query API ----

    def stats_overview(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                total = conn.execute("SELECT COUNT(*) c FROM events").fetchone()["c"]
                species_n = conn.execute(
                    "SELECT COUNT(*) c FROM species WHERE is_spectral=0"
                ).fetchone()["c"]
                days = conn.execute(
                    "SELECT COUNT(DISTINCT day) c FROM events"
                ).fetchone()["c"]
                today = date.today().isoformat()
                today_n = conn.execute(
                    "SELECT COUNT(*) c FROM events WHERE day=?", (today,)
                ).fetchone()["c"]
                top = conn.execute(
                    """
                    SELECT name, scientific, total_count, max_confidence, last_seen
                    FROM species
                    WHERE is_spectral=0 AND total_count > 0
                    ORDER BY total_count DESC, max_confidence DESC
                    LIMIT 15
                    """
                ).fetchall()
                recent_days = conn.execute(
                    """
                    SELECT day, COUNT(*) AS events,
                           COUNT(DISTINCT species) AS species
                    FROM events
                    GROUP BY day
                    ORDER BY day DESC
                    LIMIT 14
                    """
                ).fetchall()
                return {
                    "total_events": int(total),
                    "named_species": int(species_n),
                    "days_covered": int(days),
                    "today_events": int(today_n),
                    "top_species": [dict(r) for r in top],
                    "recent_days": [dict(r) for r in recent_days],
                    "db_path": str(self.db_path.relative_to(self.root))
                    if self.db_path.is_relative_to(self.root)
                    else str(self.db_path),
                    "library_root": "data/library",
                }
            finally:
                conn.close()

    def day_report(self, day: str | None = None) -> dict[str, Any]:
        d = day or date.today().isoformat()
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT species, scientific,
                           COUNT(*) AS count,
                           MAX(confidence) AS max_conf,
                           AVG(confidence) AS avg_conf,
                           MIN(created) AS first_seen,
                           MAX(created) AS last_seen,
                           SUM(CASE WHEN night = 1 THEN 1 ELSE 0 END) AS night_count,
                           SUM(CASE WHEN night = 0 OR night IS NULL THEN 1 ELSE 0 END)
                             AS day_count
                    FROM events
                    WHERE day = ?
                      AND species IS NOT NULL AND TRIM(species) != ''
                    GROUP BY species, scientific
                    ORDER BY count DESC, max_conf DESC
                    """,
                    (d,),
                ).fetchall()
                events = conn.execute(
                    """
                    SELECT uid, created, type, label, species, scientific, confidence,
                           night, duration_sec, wav, video, av_mux, spectrogram, hour
                    FROM events WHERE day = ?
                    ORDER BY created DESC
                    LIMIT 200
                    """,
                    (d,),
                ).fetchall()
                hours = conn.execute(
                    """
                    SELECT hour, COUNT(*) AS c FROM events
                    WHERE day = ? AND hour IS NOT NULL
                    GROUP BY hour ORDER BY hour
                    """,
                    (d,),
                ).fetchall()
                tot = conn.execute(
                    "SELECT COUNT(*) c FROM events WHERE day=?", (d,)
                ).fetchone()["c"]
                media = conn.execute(
                    """
                    SELECT
                      SUM(CASE WHEN (video IS NOT NULL AND video != '')
                                 OR (av_mux IS NOT NULL AND av_mux != '')
                               THEN 1 ELSE 0 END) AS with_video,
                      SUM(CASE WHEN (wav IS NOT NULL AND wav != '')
                                 AND (video IS NULL OR video = '')
                                 AND (av_mux IS NULL OR av_mux = '')
                               THEN 1 ELSE 0 END) AS audio_only,
                      SUM(CASE WHEN (wav IS NOT NULL AND wav != '')
                                 AND ((video IS NOT NULL AND video != '')
                                      OR (av_mux IS NOT NULL AND av_mux != ''))
                               THEN 1 ELSE 0 END) AS av_both,
                      SUM(CASE WHEN night = 1 THEN 1 ELSE 0 END) AS night_n,
                      SUM(CASE WHEN night = 0 OR night IS NULL THEN 1 ELSE 0 END) AS day_n,
                      SUM(CASE WHEN trigger IN ('vision_presence','night_ir_motion')
                                 OR (video IS NOT NULL AND video != '')
                               THEN 1 ELSE 0 END) AS seen_n,
                      SUM(CASE WHEN still IS NOT NULL AND still != '' THEN 1 ELSE 0 END) AS still_n
                    FROM events WHERE day = ?
                    """,
                    (d,),
                ).fetchone()
                top_hour = conn.execute(
                    """
                    SELECT hour, COUNT(*) AS c FROM events
                    WHERE day = ? AND hour IS NOT NULL
                    GROUP BY hour ORDER BY c DESC LIMIT 1
                    """,
                    (d,),
                ).fetchone()
                return {
                    "day": d,
                    "total_events": int(tot),
                    "species": [dict(r) for r in rows],
                    "species_count": len(rows),
                    "events": [dict(r) for r in events],
                    "by_hour": [
                        {"hour": int(r["hour"]), "count": int(r["c"])} for r in hours
                    ],
                    "media": {
                        "with_video": int(media["with_video"] or 0) if media else 0,
                        "audio_only": int(media["audio_only"] or 0) if media else 0,
                        "av_both": int(media["av_both"] or 0) if media else 0,
                        "night": int(media["night_n"] or 0) if media else 0,
                        "day": int(media["day_n"] or 0) if media else 0,
                        "seen": int(media["seen_n"] or 0) if media else 0,
                        "stills": int(media["still_n"] or 0) if media else 0,
                    },
                    "peak_hour": (
                        {
                            "hour": int(top_hour["hour"]),
                            "count": int(top_hour["c"]),
                        }
                        if top_hour
                        else None
                    ),
                }
            finally:
                conn.close()

    def species_list(
        self, *, named_only: bool = True, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                q = "SELECT * FROM species"
                if named_only:
                    q += " WHERE is_spectral=0"
                q += " ORDER BY total_count DESC, max_confidence DESC LIMIT ?"
                return [dict(r) for r in conn.execute(q, (limit,)).fetchall()]
            finally:
                conn.close()

    def search(
        self,
        *,
        q: str = "",
        day: str | None = None,
        species: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if day:
            clauses.append("day = ?")
            args.append(day)
        if species:
            clauses.append("species LIKE ?")
            args.append(f"%{species}%")
        if q:
            clauses.append(
                "(species LIKE ? OR label LIKE ? OR scientific LIKE ? OR wav LIKE ?)"
            )
            like = f"%{q}%"
            args.extend([like, like, like, like])
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT uid, created, day, type, label, species, scientific, confidence,
                   night, duration_sec, wav, video, av_mux, spectrogram,
                   lib_species_dir, lib_date_dir
            FROM events{where}
            ORDER BY created DESC
            LIMIT ?
        """
        args.append(limit)
        with self._lock:
            conn = self._connect()
            try:
                return [dict(r) for r in conn.execute(sql, args).fetchall()]
            finally:
                conn.close()

    @staticmethod
    def _kind_sql(kind: str | None) -> tuple[str, list[Any]]:
        """
        SQL fragment for media/role filters used by the dashboard.
        Seen = camera (vision trigger or video file).
        Heard = audio-only (wav, no video/av).
        """
        k = (kind or "").strip().lower()
        _NOISE = """
                label NOT LIKE 'feeder_sip%'
                AND label NOT LIKE 'unknown%'
                AND label NOT LIKE 'review_%'
                AND label NOT LIKE 'wing_buzz%'
                AND label NOT LIKE '%spectral%'
                AND COALESCE(species,'') NOT LIKE '%Spectral%'
                AND COALESCE(species,'') NOT LIKE '%High-pitch%'
                AND COALESCE(species,'') NOT LIKE '%Bird-like%'
                AND COALESCE(species,'') NOT LIKE '%Bird-call%'
                AND COALESCE(taxa,'') NOT IN ('exotic', 'unknown')
            """
        if not k or k in ("all",):
            # Default gallery: real visits + named IDs, not sip/hiss/exotic
            return (_NOISE, [])
        if k in ("bird", "birds"):
            return (
                f"""
                ({_NOISE})
                AND (
                  trigger IN ('day_bird', 'night_bird', 'vision_presence')
                  OR label LIKE 'bird_%'
                  OR label LIKE 'night_%'
                )
                AND label NOT LIKE 'bird_sighting%'
                AND label NOT LIKE 'feeder%'
                """,
                [],
            )
        if k in ("review", "exotic", "noise"):
            return (
                """
                label LIKE 'feeder_sip%'
                OR label LIKE 'unknown%'
                OR label LIKE 'review_%'
                OR label LIKE '%spectral%'
                OR COALESCE(taxa,'') IN ('exotic', 'unknown')
                OR species LIKE '%Spectral%'
                OR species LIKE '%High-pitch%'
                OR species LIKE '%Bird-like%'
                """,
                [],
            )
        if k in ("heard", "audio", "audio_event", "audio_only"):
            return (
                """
                (wav IS NOT NULL AND wav != '')
                AND (video IS NULL OR video = '')
                AND (av_mux IS NULL OR av_mux = '')
                """,
                [],
            )
        if k in ("seen", "sighting", "camera"):
            return (
                """
                (
                  trigger IN ('vision_presence', 'night_ir_motion', 'closeup_presence')
                  OR (video IS NOT NULL AND video != '')
                  OR (closeup IS NOT NULL AND closeup != '')
                  OR (closeup_video IS NOT NULL AND closeup_video != '')
                  OR (still IS NOT NULL AND still != '' AND trigger LIKE 'vision%')
                  OR type = 'video_clip'
                )
                """,
                [],
            )
        if k in ("av", "av_event"):
            return (
                """
                (av_mux IS NOT NULL AND av_mux != '')
                OR (
                  (wav IS NOT NULL AND wav != '')
                  AND (video IS NOT NULL AND video != '')
                )
                OR type = 'av_event'
                """,
                [],
            )
        if k in ("video", "video_clip"):
            return (
                "(video IS NOT NULL AND video != '') OR (av_mux IS NOT NULL AND av_mux != '')",
                [],
            )
        if k == "night":
            return (
                "night = 1 OR trigger LIKE 'night%' OR label LIKE 'night%'",
                [],
            )
        if k in ("day",):
            return ("night = 0 OR night IS NULL", [])
        if k in ("shelved", "nonbird", "nonbirds"):
            # Catalog does not store shelved flag yet — approximate by kind/label
            return (
                """
                kind IN ('mechanical', 'human', 'other', 'nonbird')
                OR label LIKE '%shelf%'
                OR species LIKE '%dog%' OR species LIKE '%speech%'
                """,
                [],
            )
        if k in ("hummingbird", "hummingbirds", "hummer", "hummers"):
            return (
                """
                lower(COALESCE(species,'')) LIKE '%humming%'
                OR lower(COALESCE(label,'')) LIKE '%humming%'
                OR lower(COALESCE(taxa,'')) = 'hummingbirds'
                OR lower(COALESCE(kind,'')) IN ('wing_buzz')
                """,
                [],
            )
        if k in ("spectrogram", "spectrograms", "spec"):
            return (
                "spectrogram IS NOT NULL AND spectrogram != ''",
                [],
            )
        return ("1=1", [])

    def list_page(
        self,
        *,
        day: str | None = None,
        kind: str | None = None,
        offset: int = 0,
        limit: int = 24,
        q: str = "",
    ) -> dict[str, Any]:
        """
        Paginated event list for the dashboard (whole-day review without loading all).
        Returns slim rows + total count for page controls.
        """
        limit = max(1, min(int(limit), 48))
        offset = max(0, int(offset))
        clauses: list[str] = []
        args: list[Any] = []
        if day:
            clauses.append("day = ?")
            args.append(day)
        kind_sql, kind_args = self._kind_sql(kind)
        clauses.append(f"({kind_sql})")
        args.extend(kind_args)
        if q:
            clauses.append(
                "(species LIKE ? OR label LIKE ? OR scientific LIKE ? OR trigger LIKE ?)"
            )
            like = f"%{q}%"
            args.extend([like, like, like, like])
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        select_cols = """
            uid, created, day, hour, type, label, trigger, night,
            duration_sec, peak_rms, confidence, species, scientific, kind,
            bird_hits_json, wav, wav_web, mp3, video, av_mux, spectrogram, still, zoom,
            closeup, closeup_gallery, closeup_video
        """
        with self._lock:
            conn = self._connect()
            try:
                total = int(
                    conn.execute(
                        f"SELECT COUNT(*) AS c FROM events{where}", args
                    ).fetchone()["c"]
                )
                rows = conn.execute(
                    f"""
                    SELECT {select_cols}
                    FROM events{where}
                    ORDER BY created DESC
                    LIMIT ? OFFSET ?
                    """,
                    [*args, limit, offset],
                ).fetchall()
                # Counts by media role for the same day/filter scope (for UI badges)
                media = conn.execute(
                    f"""
                    SELECT
                      COUNT(*) AS total,
                      SUM(CASE WHEN (video IS NOT NULL AND video != '')
                                 OR (av_mux IS NOT NULL AND av_mux != '')
                               THEN 1 ELSE 0 END) AS with_video,
                      SUM(CASE WHEN (wav IS NOT NULL AND wav != '')
                                 AND (video IS NULL OR video = '')
                                 AND (av_mux IS NULL OR av_mux = '')
                               THEN 1 ELSE 0 END) AS audio_only,
                      SUM(CASE WHEN night = 1 THEN 1 ELSE 0 END) AS night_n,
                      SUM(CASE WHEN trigger IN ('vision_presence','night_ir_motion')
                                 OR (video IS NOT NULL AND video != '')
                               THEN 1 ELSE 0 END) AS seen_n
                    FROM events{where}
                    """,
                    args,
                ).fetchone()
            finally:
                conn.close()

        items: list[dict[str, Any]] = []
        for r in rows:
            row = dict(r)
            hits = []
            raw_hits = row.pop("bird_hits_json", None)
            if raw_hits:
                try:
                    hits = json.loads(raw_hits) if isinstance(raw_hits, str) else raw_hits
                except Exception:
                    hits = []
            if isinstance(hits, list) and len(hits) > 3:
                hits = hits[:3]
            has_video = bool(row.get("video") or row.get("av_mux"))
            has_wav = bool(row.get("wav") or row.get("wav_web") or row.get("mp3"))
            trig = str(row.get("trigger") or "")
            seen = trig in ("vision_presence", "night_ir_motion", "closeup_presence") or has_video
            heard_only = has_wav and not has_video
            if has_video and has_wav:
                row["type"] = row.get("type") or "av_event"
            elif has_video:
                row["type"] = row.get("type") or "video_clip"
            elif has_wav:
                row["type"] = row.get("type") or "audio_event"
            row["bird_hits"] = hits or None
            raw_cgal = row.get("closeup_gallery")
            if isinstance(raw_cgal, str) and raw_cgal:
                try:
                    row["closeup_gallery"] = json.loads(raw_cgal)
                except Exception:
                    row["closeup_gallery"] = None
            row["seen_on_camera"] = bool(seen)
            row["video_skipped"] = "heard_not_seen" if heard_only else None
            row["media_role"] = (
                "av"
                if has_video and has_wav
                else ("video" if has_video else ("audio" if has_wav else "still"))
            )
            items.append(row)

        return {
            "items": items,
            "count": len(items),
            "total": total,
            "offset": offset,
            "limit": limit,
            "page": (offset // limit) + 1 if limit else 1,
            "pages": max(1, (total + limit - 1) // limit) if limit else 1,
            "has_more": offset + len(items) < total,
            "day": day,
            "kind": kind or "",
            "media_counts": {
                "total": int(media["total"] or 0) if media else total,
                "with_video": int(media["with_video"] or 0) if media else 0,
                "audio_only": int(media["audio_only"] or 0) if media else 0,
                "night": int(media["night_n"] or 0) if media else 0,
                "seen": int(media["seen_n"] or 0) if media else 0,
            },
            "source": "catalog",
        }

    def trend(self, *, days: int = 14) -> list[dict[str, Any]]:
        start = (date.today() - timedelta(days=max(1, days) - 1)).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT day,
                           COUNT(*) AS events,
                           SUM(CASE WHEN night=0 THEN 1 ELSE 0 END) AS day_events,
                           SUM(CASE WHEN night=1 THEN 1 ELSE 0 END) AS night_events,
                           COUNT(DISTINCT CASE WHEN kind='bird' THEN species END) AS species
                    FROM events
                    WHERE day >= ?
                    GROUP BY day
                    ORDER BY day
                    """,
                    (start,),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def species_groups(self, *, limit: int = 500) -> list[dict[str, Any]]:
        """All label/species buckets with counts for the archive browser."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT
                      COALESCE(NULLIF(species,''), NULLIF(label,''), 'unknown') AS name,
                      MAX(scientific) AS scientific,
                      MAX(kind) AS kind,
                      COUNT(*) AS count,
                      MAX(confidence) AS max_confidence,
                      MAX(created) AS last_seen,
                      MIN(created) AS first_seen,
                      SUM(CASE WHEN night=1 THEN 1 ELSE 0 END) AS night_count,
                      SUM(CASE WHEN video IS NOT NULL OR av_mux IS NOT NULL THEN 1 ELSE 0 END) AS with_video
                    FROM events
                    GROUP BY COALESCE(NULLIF(species,''), NULLIF(label,''), 'unknown')
                    ORDER BY count DESC, last_seen DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def spectrogram_page(
        self,
        *,
        species: str | None = None,
        day: str | None = None,
        offset: int = 0,
        limit: int = 24,
        q: str = "",
    ) -> dict[str, Any]:
        """Paginated spectrogram catalog for the dedicated viewer page."""
        limit = max(1, min(int(limit), 48))
        offset = max(0, int(offset))
        base = ["spectrogram IS NOT NULL", "spectrogram != ''"]
        base_args: list[Any] = []
        # Default catalog is for viewing pleasure — hide hiss / rumble / unnamed blips
        if not species and not q:
            base.append(
                """
                lower(COALESCE(species,'')) NOT IN (
                  'mechanical/rumble','high-pitch bird-like','sighting','motion',
                  'feeder sip','unknown','unknown sound'
                )
                AND COALESCE(species,'') NOT LIKE '%Spectral%'
                AND COALESCE(species,'') NOT LIKE '%Bird-like%'
                AND COALESCE(species,'') NOT LIKE '%Bird-call%'
                AND label NOT LIKE 'night_blip%'
                AND COALESCE(kind,'') NOT IN ('mechanical','human')
                """
            )
        if day:
            base.append("day = ?")
            base_args.append(day)
        if q:
            base.append("(species LIKE ? OR label LIKE ? OR scientific LIKE ?)")
            like = f"%{q}%"
            base_args.extend([like, like, like])
        clauses = list(base)
        args: list[Any] = list(base_args)
        if species:
            clauses.append("(species LIKE ? OR label LIKE ?)")
            like_sp = f"%{species}%"
            args.extend([like_sp, like_sp])
        where = " WHERE " + " AND ".join(clauses)
        where_sp = " WHERE " + " AND ".join(base)
        with self._lock:
            conn = self._connect()
            try:
                total = int(
                    conn.execute(
                        f"SELECT COUNT(*) AS c FROM events{where}", args
                    ).fetchone()["c"]
                )
                species_rows = conn.execute(
                    f"""
                    SELECT COALESCE(NULLIF(species,''), 'Unidentified') AS name,
                           COUNT(*) AS count
                    FROM events{where_sp}
                    GROUP BY COALESCE(NULLIF(species,''), 'Unidentified')
                    ORDER BY count DESC
                    LIMIT 80
                    """,
                    base_args,
                ).fetchall()
                rows = conn.execute(
                    f"""
                    SELECT uid, created, day, hour, type, label, species, scientific,
                           kind, confidence, duration_sec, night, wav, wav_web, mp3,
                           spectrogram, still, zoom, video
                    FROM events{where}
                    ORDER BY created DESC
                    LIMIT ? OFFSET ?
                    """,
                    [*args, limit, offset],
                ).fetchall()
            finally:
                conn.close()
        items = [dict(r) for r in rows]
        pages = max(1, (total + limit - 1) // limit)
        return {
            "items": items,
            "total": total,
            "offset": offset,
            "limit": limit,
            "pages": pages,
            "page": (offset // limit) + 1,
            "has_more": offset + len(items) < total,
            "species": [dict(r) for r in species_rows],
            "day": day,
        }

    def events_missing_spectrogram(
        self,
        *,
        species_like: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """WAV events that still need a catalog spectrogram."""
        clauses = [
            "wav IS NOT NULL",
            "wav != ''",
            "(spectrogram IS NULL OR spectrogram = '')",
        ]
        args: list[Any] = []
        if species_like:
            clauses.append("(species LIKE ? OR label LIKE ?)")
            like = f"%{species_like}%"
            args.extend([like, like])
        where = " WHERE " + " AND ".join(clauses)
        with self._lock:
            conn = self._connect()
            try:
                return [
                    dict(r)
                    for r in conn.execute(
                        f"""
                        SELECT uid, created, day, species, scientific, label, wav,
                               spectrogram
                        FROM events{where}
                        ORDER BY created DESC
                        LIMIT ?
                        """,
                        [*args, int(limit)],
                    ).fetchall()
                ]
            finally:
                conn.close()

    def events_for_species(
        self,
        name: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                return [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT uid, created, day, hour, type, label, trigger, night,
                               duration_sec, peak_rms, confidence, species, scientific,
                               kind, bird_hits_json, wav, wav_web, mp3, video, av_mux,
                               spectrogram, still, lib_species_dir, lib_date_dir
                        FROM events
                        WHERE species = ? OR label = ? OR label LIKE ?
                        ORDER BY created DESC
                        LIMIT ? OFFSET ?
                        """,
                        (name, name, f"%{name}%", limit, offset),
                    ).fetchall()
                ]
            finally:
                conn.close()

    def set_event_media(
        self,
        uid: str,
        *,
        spectrogram: str | None = None,
        zoom: str | None = None,
        still: str | None = None,
        organize: bool = True,
    ) -> None:
        """Fill in media paths without clobbering the rest of the event."""
        fields: dict[str, str] = {}
        if spectrogram:
            fields["spectrogram"] = spectrogram
        if zoom:
            fields["zoom"] = zoom
        if still:
            fields["still"] = still
        if not fields:
            return
        with self._lock:
            conn = self._connect()
            try:
                sets = ", ".join(f"{k}=COALESCE(?, {k})" for k in fields)
                conn.execute(
                    f"UPDATE events SET {sets}, updated_at=? WHERE uid=?",
                    [*fields.values(), datetime.now().isoformat(timespec="seconds"), uid],
                )
                row = conn.execute(
                    "SELECT * FROM events WHERE uid=?", (uid,)
                ).fetchone()
                conn.commit()
            finally:
                conn.close()
        if organize and row:
            item = dict(row)
            if spectrogram:
                item["spectrogram"] = spectrogram
            if zoom:
                item["zoom"] = zoom
            if still:
                item["still"] = still
            try:
                from birdwatch.species_names import library_bucket

                bucket, folder, common = library_bucket(
                    str(item.get("species") or ""),
                    str(item.get("scientific") or ""),
                    kind=str(item.get("kind") or ""),
                    shelved=bool(item.get("shelved")),
                    label=str(item.get("label") or ""),
                )
                if bucket != "skip":
                    self._organize_media(
                        item,
                        common,
                        str(item.get("day") or ""),
                        bucket=bucket,
                        folder=folder,
                    )
            except Exception:
                log.exception("organize after set_event_media failed")

    def get_event(self, uid: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM events WHERE uid = ?", (uid,)
                ).fetchone()
                return dict(row) if row else None
            finally:
                conn.close()

    def update_event_fields(
        self,
        uid: str,
        *,
        species: str | None = None,
        scientific: str | None = None,
        label: str | None = None,
        kind: str | None = None,
        notes_extra: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Human corrections for archive training (updates SQLite row)."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM events WHERE uid = ?", (uid,)
                ).fetchone()
                if not row:
                    return None
                cur = dict(row)
                if species is not None:
                    cur["species"] = species
                if scientific is not None:
                    cur["scientific"] = scientific
                if label is not None:
                    cur["label"] = label
                if kind is not None:
                    cur["kind"] = kind
                now = datetime.now().isoformat(timespec="seconds")
                conn.execute(
                    """
                    UPDATE events SET species=?, scientific=?, label=?, kind=?, updated_at=?
                    WHERE uid=?
                    """,
                    (
                        cur.get("species"),
                        cur.get("scientific"),
                        cur.get("label"),
                        cur.get("kind"),
                        now,
                        uid,
                    ),
                )
                # Keep species table counts loosely accurate
                if species:
                    conn.execute(
                        """
                        INSERT INTO species(name, scientific, first_seen, last_seen,
                                            total_count, max_confidence, is_spectral)
                        VALUES(?,?,?,?,1,?,0)
                        ON CONFLICT(name) DO UPDATE SET
                          last_seen=excluded.last_seen,
                          scientific=COALESCE(excluded.scientific, species.scientific)
                        """,
                        (
                            species,
                            scientific or cur.get("scientific") or "",
                            cur.get("created") or now,
                            now,
                            float(cur.get("confidence") or 0),
                        ),
                    )
                conn.commit()
                if notes_extra:
                    cur["corrections"] = notes_extra
                cur["updated_at"] = now
                return cur
            finally:
                conn.close()

    def all_events(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        q: str = "",
        day: str | None = None,
        night: bool | None = None,
        has_video: bool | None = None,
        kind: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Paginated full-archive query for the review service."""
        clauses: list[str] = []
        args: list[Any] = []
        if day:
            clauses.append("day = ?")
            args.append(day)
        if night is not None:
            clauses.append("night = ?")
            args.append(1 if night else 0)
        if has_video is True:
            clauses.append("(video IS NOT NULL OR av_mux IS NOT NULL)")
        elif has_video is False:
            clauses.append("(video IS NULL AND av_mux IS NULL)")
        if kind:
            clauses.append("kind = ?")
            args.append(kind)
        if q:
            clauses.append(
                "(species LIKE ? OR label LIKE ? OR scientific LIKE ? OR kind LIKE ?)"
            )
            like = f"%{q}%"
            args.extend([like, like, like, like])
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            conn = self._connect()
            try:
                total = conn.execute(
                    f"SELECT COUNT(*) c FROM events{where}", args
                ).fetchone()["c"]
                rows = conn.execute(
                    f"""
                    SELECT uid, created, day, hour, type, label, trigger, night,
                           duration_sec, peak_rms, confidence, species, scientific,
                           kind, wav, wav_web, mp3, video, av_mux, spectrogram, still
                    FROM events{where}
                    ORDER BY created DESC
                    LIMIT ? OFFSET ?
                    """,
                    args + [limit, offset],
                ).fetchall()
                return [dict(r) for r in rows], int(total)
            finally:
                conn.close()
