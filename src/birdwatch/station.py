"""Orchestrates audio + video + night IR with thermal-aware budgets."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from birdwatch.audio_capture import AudioStation, _is_night
from birdwatch.audio_monitor import AudioMonitor
from birdwatch.av_export import export_synced_event
from birdwatch.catalog import Catalog
from birdwatch.config import Settings, load_settings
from birdwatch.gallery_dedupe import dedupe_items, items_overlap, merge_items
from birdwatch.kinect import KinectCapture
from birdwatch.uvc_capture import UvcCapture
from birdwatch.light_sense import LightScheduler, LightSenseConfig
from birdwatch.training import TrainingStore
from birdwatch.video_clips import export_clip
from birdwatch.vision import BirdDetector, Detection

log = logging.getLogger(__name__)


class Station:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.settings.ensure_dirs()
        self.audio = AudioStation(self.settings, on_event=self._on_audio_event)
        self.video = KinectCapture(self.settings)
        close_cfg = getattr(self.settings.vision, "closeup", None)
        self.closeup: UvcCapture | None = (
            UvcCapture(self.settings)
            if close_cfg is not None and getattr(close_cfg, "enabled", False)
            else None
        )
        self.detector = BirdDetector(self.settings) if self.settings.vision.enabled else None
        self.audio_monitor = AudioMonitor(self.audio)
        self.training = TrainingStore(self.settings.root)
        self.catalog = Catalog(self.settings.root)
        self._stop = threading.Event()
        self._vision_thread: threading.Thread | None = None
        self._gallery: list[dict[str, Any]] = []
        self._gallery_lock = threading.RLock()
        self._gallery_version: int = 0  # bumped on each add — API cache key
        self._presence = False
        self._presence_since: float | None = None
        self._clip_armed_until: float | None = None  # wall time to finalize 25s post
        self._clip_anchor_t: float | None = None  # appearance time
        self._last_clip_t = 0.0
        self._clip_cooldown = 8.0  # per-visit floor; zone cooldown is tighter
        self._last_clip_zone: dict[str, float] = {}
        self._arm_still: np.ndarray | None = None
        self._arm_zoom: np.ndarray | None = None
        self._annotated_jpeg: bytes | None = None
        self._live_jpeg_raw: bytes | None = None
        self._live_jpeg_ann: bytes | None = None
        self._live_encode_t: float = 0.0
        self._live_encode_n: int = 0
        self._live_encode_fps: float = 0.0
        self._zoom_jpeg: bytes | None = None
        self._thermal_c: float | None = None
        self._night = False
        # Live visit zoom crops (capped — full portrait enhance is export-only)
        self._zoom_buf: list[np.ndarray] = []
        self._zoom_buf_t: float = 0.0
        self._mem_pressure: bool = False
        self._last_mem_check_t: float = 0.0
        # Multi-viewer load shedding (phones/laptops on LAN)
        self._viewer_lock = threading.Lock()
        self._mjpeg_clients: int = 0
        self._viewer_hits: list[float] = []  # recent status/live hits
        ls = getattr(self.settings.night_audio, "light_sensing", None)
        self.light = LightScheduler(
            LightSenseConfig(**(ls.model_dump() if ls is not None else {}))
        )
        self._clock_night = False
        self._last_vision_bird_t: float = 0.0
        # Serialize heavy clip export — concurrent full-res BGR decode was OOM root cause
        self._export_sem = threading.Semaphore(1)
        self._export_q: list[tuple] = []
        self._export_q_lock = threading.Lock()
        self._export_thread: threading.Thread | None = None
        self._live_thread: threading.Thread | None = None
        self._closeup_thread: threading.Thread | None = None
        self._closeup_presence = False
        self._closeup_presence_since: float | None = None
        self._closeup_last_only_t = 0.0
        self._closeup_last_hunt_t = 0.0
        self._closeup_prev_gray: np.ndarray | None = None
        self._load_existing_gallery()

    def start(self) -> None:
        # If we boot at night, request IR *before* the grabber starts so we don't
        # briefly open color then thrash a mode switch.
        hour = datetime.now().hour
        clock_night = self.settings.night_audio.enabled and _is_night(
            hour,
            self.settings.night_audio.start_hour,
            self.settings.night_audio.end_hour,
        )
        self._clock_night = clock_night
        # Never carry stale daytime brightness into night boot (caused all-night RGB)
        if clock_night:
            self.light.reset_brightness("boot_night")
        boot_night = self.light.decide(
            clock_night=clock_night,
            hour=hour,
            currently_night=clock_night,
        )
        self._night = boot_night
        want_ir = bool(boot_night and self.settings.vision.night_ir.enabled)
        self.video.set_prefer_ir(want_ir)
        # Seed probe cooldown so boot-into-night does not immediately flip IR→RGB
        if boot_night:
            self.light.note_entered_night()
        if self.detector:
            self.detector.set_night_mode(boot_night)
        if want_ir:
            log.info("Boot at night — starting grabber in IR mode (light sensing on)")
        else:
            log.info("Boot at day — RGB color (light sensing on)")
        self.video.start()
        if self.closeup:
            self.closeup.start()
        self._stop.clear()
        if self.detector:
            self._vision_thread = threading.Thread(
                target=self._vision_loop, name="vision", daemon=True
            )
            self._vision_thread.start()
        # Live JPEG encoder is independent of YOLO/export so the dashboard never freezes
        self._live_thread = threading.Thread(
            target=self._live_encode_loop, name="live-encode", daemon=True
        )
        self._live_thread.start()
        self._export_thread = threading.Thread(
            target=self._export_worker, name="clip-export", daemon=True
        )
        self._export_thread.start()
        if self.closeup and self.detector:
            self._closeup_thread = threading.Thread(
                target=self._closeup_vision_loop, name="closeup-vision", daemon=True
            )
            self._closeup_thread.start()
        self.audio.start()
        # AudioMonitor (spectrum/waterfall/listen) is optional lab tooling — do NOT
        # start 20Hz FFT by default. Main dashboard never needs it; /audio page
        # calls ensure_audio_monitor() when opened.
        self._audio_monitor_wanted = False
        log.info(
            "Station started: %s (audio monitor lazy — open /audio to enable)",
            self.settings.station.name,
        )

    def ensure_audio_monitor(self) -> None:
        """Start the live mic lab monitor on demand (spectrum / listen page)."""
        if self._audio_monitor_wanted:
            return
        self._audio_monitor_wanted = True
        try:
            self.audio_monitor.start()
            log.info("Audio monitor started (on-demand for /audio lab)")
        except Exception:
            log.exception("audio monitor start failed")
            self._audio_monitor_wanted = False

    def stop(self) -> None:
        self._stop.set()
        if self._vision_thread:
            self._vision_thread.join(timeout=5)
        if self._live_thread:
            self._live_thread.join(timeout=3)
        if self._export_thread:
            self._export_thread.join(timeout=8)
        if self._closeup_thread:
            self._closeup_thread.join(timeout=4)
        try:
            self.audio_monitor.stop()
        except Exception:
            pass
        self.video.stop()
        if self.closeup:
            try:
                self.closeup.stop()
            except Exception:
                pass
        self.audio.stop()
        log.info("Station stopped")

    def status_lite(self) -> dict[str, Any]:
        """
        Fast dashboard poll payload — never touches training JSON or heavy catalog.
        Critical for multi-phone Wi‑Fi: must not stall the HTTP event loop.
        """
        a = self.audio.stats
        mode = self.video.mode or "none:color"
        stream = mode.split(":")[-1] if mode else "color"
        return {
            "station": self.settings.station.name,
            "time": datetime.now().isoformat(timespec="seconds"),
            "headless": True,
            "night": self._night,
            "vision_stream": stream,
            "night_clock": self._clock_night,
            "light": self.light.status_dict(),
            "audio": {
                "live": a.get("live"),
                "rms": a.get("rms"),
                "bird_backend": a.get("bird_backend"),
                "last_bird": a.get("last_bird"),
                "events_day": a.get("events_day"),
                "events_night": a.get("events_night"),
                "events_rejected_day": a.get("events_rejected_day"),
                "filled_sec": a.get("filled_sec"),
                "night": a.get("night"),
            },
            "video": {
                "fps": round(self.video.fps, 2),
                "mode": mode,
                "buffer_sec": round(self.video.ring.duration_filled(), 2),
                "buffer_frames": len(self.video.ring),
                "target_fps": self.settings.buffers.video.target_fps,
            },
            "presence": self._presence,
            "presence_since": self._presence_since,
            "clip_armed_until": self._clip_armed_until,
            "thermal_c": self._thermal_c,
            "memory": {
                "rss_mb": round(_read_self_rss_mb() or 0.0, 1),
                "pressure": bool(self._mem_pressure),
                "zoom_buf": len(self._zoom_buf),
            },
            "viewers": self.viewer_stats(),
            "gallery_count": len(self._gallery),
            "live_encode_fps": round(self._live_encode_fps, 1),
            "infer_ms": round(
                float(getattr(self.detector, "_last_infer_ms", 0.0) or 0.0), 1
            )
            if self.detector
            else None,
            "depth": {
                "live": bool(getattr(self.video, "depth_live", False)),
                "mm": getattr(self.detector, "last_depth_mm", None)
                if self.detector
                else None,
                "enabled": bool(
                    getattr(self.settings.buffers.video, "enable_depth", False)
                ),
            },
            "bird_backend": a.get("bird_backend"),
            "last_bird": a.get("last_bird"),
            "sample_rate": self.settings.buffers.audio.sample_rate,
            "external_audio": (a.get("external") or {}),
            "spec_fmax": self.settings.night_audio.spec_fmax,
            "capture_fps": round(self.video.fps, 2),
            "closeup": (
                self.closeup.status_dict()
                if self.closeup
                else {"enabled": False, "live": False}
            ),
        }

    def status(self) -> dict[str, Any]:
        self._thermal_c = _read_cpu_temp()
        a = self.audio.stats
        base = self.status_lite()
        base.update(
            {
                "clip_window": {
                    "pre_sec": self.settings.vision.clip.pre_roll_sec,
                    "post_sec": self.settings.vision.clip.post_roll_sec,
                },
                "night_policy": {
                    "audio": "blips_only",
                    "video": "motion_clips_only",
                    "continuous_archive": bool(
                        getattr(
                            self.settings.night_audio, "continuous_archive", False
                        )
                    ),
                    "continuous_video": False,
                },
                "audio": a,
                "thermal_c": self._thermal_c,
                "vision_every_n": (
                    self.settings.vision.detect_every_n_frames
                    if self.detector
                    else None
                ),
                "feeder_rois": {
                    "enabled": bool(
                        getattr(
                            getattr(self.settings.vision, "feeder_rois", None),
                            "enabled",
                            False,
                        )
                    ),
                    "zones": [
                        {"name": z.name, "box": list(z.box)}
                        for z in (
                            getattr(
                                getattr(self.settings.vision, "feeder_rois", None),
                                "zones",
                                [],
                            )
                            or []
                        )
                    ],
                },
                "catalog": {
                    "db": "data/catalog.db",
                    "library": "data/library",
                },
            }
        )
        # training counts only on full status (was killing every lite poll)
        try:
            base["training_counts"] = self.training.export_training_set()["counts"]
        except Exception:
            base["training_counts"] = {}
        return base

    @property
    def gallery_version(self) -> int:
        return int(self._gallery_version)

    def gallery(self, limit: int = 48, kind: str | None = None) -> list[dict]:
        with self._gallery_lock:
            # For filtered views (Seen/Night/Shelved), scan the full in-memory
            # gallery — a tiny newest-slice was dropping older vision clips.
            k_pre = (kind or "").lower()
            if k_pre in (
                "seen",
                "sighting",
                "night",
                "shelved",
                "nonbird",
                "nonbirds",
                "heard",
                "audio",
                "audio_event",
                "review",
                "exotic",
                "birds",
                "bird",
                "hummingbird",
                "hummingbirds",
                "hummer",
                "hummers",
                "spectrogram",
                "spectrograms",
                "spec",
            ):
                raw = list(self._gallery)
            else:
                # Default/all: only newest slice needed for this page (Wi‑Fi speed)
                raw = list(self._gallery)[: max(limit * 4, 80)]
            items = dedupe_items(raw)
        # Default bird feed: hide shelved non-birds (still on disk under data/shelf/)
        if not kind or kind.lower() in ("", "all", "bird", "birds"):
            def _noisy(i: dict) -> bool:
                lab = str(i.get("label") or "").lower()
                sp = str(i.get("species") or "").lower()
                taxa = str(i.get("taxa") or "").lower()
                return (
                    lab.startswith("feeder_sip")
                    or lab.startswith("unknown")
                    or lab.startswith("review_")
                    or lab.startswith("wing_buzz")
                    or "spectral" in lab
                    or "high-pitch" in sp
                    or "bird-like" in sp
                    or "bird-call" in sp
                    or "spectral" in sp
                    or taxa in ("exotic", "unknown")
                )

            items = [i for i in items if not i.get("shelved")]
            if kind and kind.lower() in ("bird", "birds"):
                items = [
                    i
                    for i in items
                    if not _noisy(i)
                    and (
                        str(i.get("trigger") or "") in ("day_bird", "night_bird")
                        or str(i.get("label") or "").startswith("bird_")
                    )
                    and "sighting" not in str(i.get("label") or "").lower()
                ]
            else:
                items = [i for i in items if not _noisy(i)]
        if kind:
            k = kind.lower()
            if k in ("av", "av_event"):
                items = [
                    i
                    for i in items
                    if i.get("type") == "av_event"
                    or (i.get("wav") and (i.get("video") or i.get("av_mux")))
                ]
            elif k in ("audio", "audio_event", "heard", "audio_only"):
                # Heard = sound only (no video file). A/V clips stay under Seen / A/V.
                items = [
                    i
                    for i in items
                    if (i.get("wav") or i.get("wav_web") or i.get("mp3"))
                    and not i.get("video")
                    and not i.get("av_mux")
                    and not i.get("shelved")
                ]
            elif k in ("seen", "sighting", "camera"):
                # Seen = camera path: vision trigger and/or video stills
                items = [
                    i
                    for i in items
                    if _is_seen_event(i)
                    or i.get("video")
                    or i.get("av_mux")
                    or str(i.get("trigger") or "")
                    in ("vision_presence", "night_ir_motion")
                ]
            elif k in ("video", "video_clip"):
                items = [i for i in items if i.get("video") or i.get("av_mux")]
            elif k in ("shelved", "nonbird", "nonbirds"):
                items = [i for i in items if i.get("shelved")]
            elif k == "night":
                items = [
                    i
                    for i in items
                    if i.get("night")
                    or str(i.get("label", "")).startswith("night")
                    or i.get("stream") == "ir"
                ]
            elif k in ("review", "exotic", "noise"):
                items = [
                    i
                    for i in items
                    if (
                        str(i.get("label") or "").startswith("feeder_sip")
                        or str(i.get("label") or "").startswith("unknown")
                        or str(i.get("label") or "").startswith("review_")
                        or "spectral" in str(i.get("label") or "").lower()
                        or str(i.get("taxa") or "") in ("exotic", "unknown")
                    )
                ]
            elif k in ("hummingbird", "hummingbirds", "hummer", "hummers"):
                items = [
                    i
                    for i in items
                    if "humming" in str(i.get("species") or "").lower()
                    or "humming" in str(i.get("label") or "").lower()
                    or str(i.get("taxa") or "").lower() == "hummingbirds"
                    or str(i.get("kind") or "").lower() == "wing_buzz"
                ]
            elif k in ("spectrogram", "spectrograms", "spec"):
                items = [i for i in items if i.get("spectrogram")]
            elif k not in ("all", "bird", "birds", ""):
                items = [
                    i
                    for i in items
                    if i.get("type", "").startswith(k) or i.get("type") == k
                ]
        # attach training tags
        out = []
        for it in items[:limit]:
            row = dict(it)
            key = TrainingStore.key_for(row)
            ann = self.training.get(key)
            if ann:
                row["training"] = ann
            row["training_key"] = key
            out.append(row)
        return out

    def zoom_jpeg(self) -> bytes | None:
        return self._zoom_jpeg

    def manual_audio_clip(self, seconds: float = 10.0) -> dict | None:
        path = self.audio.clip_last(seconds, label="manual")
        if not path:
            return None
        for ev in self.audio.recent_events(5):
            if ev.get("label") == "manual":
                meta = self._attach_video_to_audio_meta(ev)
                self._add_gallery(meta)
                return meta
        return {"type": "audio_event", "wav": str(path)}

    def _on_audio_event(self, ev: dict) -> None:
        meta = ev.get("meta") or {}
        if not meta and ev.get("path"):
            meta = {
                "type": "audio_event",
                "label": ev.get("label", "audio"),
                "wav": str(Path(ev["path"]).relative_to(self.settings.root))
                if Path(ev["path"]).is_absolute()
                else ev["path"],
                "start_t": ev.get("start_t"),
                "end_t": ev.get("end_t"),
                "peak_rms": ev.get("peak_rms"),
                "bird_hits": ev.get("bird_hits"),
                "trigger": ev.get("trigger"),
                "night": ev.get("night"),
                "created": datetime.now().isoformat(timespec="seconds"),
            }
        # Video only when camera recently saw a bird (saves disk/Wi‑Fi)
        want_video = bool(self.settings.audio_events.sync_video)
        only_seen = bool(
            getattr(self.settings.audio_events, "video_only_when_seen", True)
        )
        seen_win = float(
            getattr(self.settings.audio_events, "seen_window_sec", 15.0)
        )
        seen = (time.time() - self._last_vision_bird_t) <= seen_win
        # Night motion clips use label bird_sighting / night_motion separately
        if meta.get("trigger") in ("vision_presence", "night_ir_motion"):
            seen = True
        meta["seen_on_camera"] = bool(seen)
        if not meta.get("taxa"):
            hits = meta.get("bird_hits") or []
            top = hits[0] if hits else {}
            try:
                from birdwatch.pnw import infer_taxa

                meta["taxa"] = infer_taxa(
                    str(top.get("species") or meta.get("label") or ""),
                    str(top.get("scientific") or ""),
                    kind=str(top.get("kind") or ""),
                )
            except Exception:
                meta["taxa"] = top.get("kind") if top else None
        if want_video and meta.get("start_t") and meta.get("end_t"):
            if only_seen and not seen:
                meta["video_skipped"] = "heard_not_seen"
                log.info(
                    "Audio-only (heard, not seen on camera): %s",
                    meta.get("label"),
                )
            else:
                with self._export_sem:
                    meta = self._attach_video_to_audio_meta(meta)
        # Shelf non-birds out of main dashboard (still on disk)
        if getattr(self.settings.audio_events, "shelf_nonbirds", True):
            try:
                from birdwatch.shelf import maybe_shelf_event

                meta = maybe_shelf_event(self.settings, meta)
            except Exception:
                log.exception("shelf failed")
        self._add_gallery(meta)

    def _attach_video_to_audio_meta(self, meta: dict) -> dict:
        start_t = float(meta.get("start_t") or 0)
        end_t = float(meta.get("end_t") or 0)
        if end_t <= start_t:
            return meta
        frames = self.video.window_frames(
            start_t, end_t, max_frames=48, max_side=960
        )
        if len(frames) < 2:
            return meta

        # Prefer live zoom buffer; if empty (audio-only trigger), re-scan clip for birds
        zoom_frames: list = list(self._zoom_buf or [])[:12]
        label_l = str(meta.get("label") or "").lower()
        is_hummer = "humming" in label_l or "hummer" in label_l
        if (
            self.detector is not None
            and (not zoom_frames or is_hummer)
            and not self._mem_pressure
            and not self.multi_viewer_busy()
        ):
            try:
                harvested = self.detector.harvest_zooms(
                    frames,
                    max_samples=8 if is_hummer else 5,
                    min_conf=0.32 if is_hummer else 0.38,
                )
                if harvested:
                    # Prefer harvested tight crops when present
                    zoom_frames = (harvested + zoom_frames)[:12]
                    log.info(
                        "Harvested %d zoom crops for %s",
                        len(harvested),
                        meta.get("label"),
                    )
            except Exception:
                log.exception("zoom harvest failed")

        vmeta = export_clip(
            self.settings,
            frames,
            label=str(meta.get("label", "event")),
            zoom_frames=zoom_frames or None,
            meta_extra={"trigger": meta.get("trigger"), "synced_from": "audio"},
        )
        del frames, zoom_frames
        if vmeta:
            meta["video"] = vmeta.get("video")
            meta["still"] = vmeta.get("still")
            meta["zoom"] = vmeta.get("zoom")
            if vmeta.get("zoom_video"):
                meta["zoom_video"] = vmeta.get("zoom_video")
            if meta.get("wav"):
                meta["type"] = "av_event"
                try:
                    from birdwatch.media_web import make_review_mp4
                    from datetime import datetime as _dt

                    ts = _dt.now().strftime("%Y%m%d_%H%M%S")
                    safe = "".join(
                        c if c.isalnum() or c in "-_" else "_"
                        for c in str(meta.get("label", "event"))
                    )[:40]
                    clips_v = self.settings.abs(self.settings.paths.clips) / "video"
                    mux = make_review_mp4(
                        self.settings.root / meta["video"],
                        self.settings.root / meta["wav"],
                        clips_v / f"{safe}_{ts}_av.mp4",
                        max_height=480,
                        crf=26,
                    )
                    if mux:
                        meta["av_mux"] = str(mux.relative_to(self.settings.root))
                    # Also mux zoom video + audio when we have a tight crop reel
                    zv = meta.get("zoom_video")
                    if zv:
                        zpath = self.settings.root / zv
                        if zpath.is_file():
                            zmux = make_review_mp4(
                                zpath,
                                self.settings.root / meta["wav"],
                                clips_v / f"{safe}_{ts}_zoom_av.mp4",
                                max_height=640,
                                crf=24,
                            )
                            if zmux:
                                meta["zoom_av"] = str(
                                    zmux.relative_to(self.settings.root)
                                )
                except Exception:
                    log.exception("mux failed")
        return meta

    def _apply_schedule(self, night: bool, *, reason: str) -> None:
        """
        Apply day/night policy and IR preference.

        Critical: always re-assert prefer_ir after a light probe ends.
        The old early-return when night==self._night left the grabber stuck
        on RGB for the entire night after the first dawn/dusk probe.
        """
        mode_changed = night != self._night
        self._night = night
        want_ir = bool(night and self.settings.vision.night_ir.enabled)
        # Don't thrash grabber mid light-probe; probe already forced color
        if not self.light.probing:
            self.video.set_prefer_ir(want_ir)
        if self.detector:
            self.detector.set_night_mode(night)
        if not mode_changed:
            return
        self._presence = False
        self._presence_since = None
        self._clip_armed_until = None
        self._clip_anchor_t = None
        # Avoid probing the instant we enter night (would flip IR→RGB immediately)
        if night:
            self.light.note_entered_night()
        log.info(
            "Schedule → %s (%s, prefer_ir=%s, light=%s)",
            "night" if night else "day",
            reason,
            want_ir and not self.light.probing,
            self.light.brightness,
        )

    def _vision_loop(self) -> None:
        assert self.detector is not None
        miss = 0
        conf_hold = 0.0
        label_hold = "bird"
        while not self._stop.is_set():
            now = time.time()
            hour = datetime.fromtimestamp(now).hour
            clock_night = self.settings.night_audio.enabled and _is_night(
                hour,
                self.settings.night_audio.start_hour,
                self.settings.night_audio.end_hour,
            )
            self._clock_night = clock_night

            # Light probe: only when actually streaming IR (not "we think night")
            stream_kind = (self.video.mode or "").split(":")[-1]
            is_ir_stream = stream_kind == "ir"
            if self.light.should_probe(is_ir=is_ir_stream, hour=hour, now=now):
                self.light.begin_probe(now)
                self.video.set_prefer_ir(False)

            was_probing = self.light.probing
            still_probing = self.light.probe_tick(now)
            # Probe just ended → force re-apply so prefer_ir restores to IR
            if was_probing and not still_probing:
                night_after = self.light.decide(
                    clock_night=clock_night,
                    hour=hour,
                    currently_night=self._night,
                    now=now,
                )
                self._apply_schedule(night_after, reason="probe_end")

            temp = _read_cpu_temp()
            self._thermal_c = temp
            if temp is not None and temp > 88:
                time.sleep(0.25)

            # Soft memory throttle before more allocations (export thrash recovery)
            self._maybe_update_mem_pressure(now)

            frame = self.video.latest_bgr()
            if frame is None:
                time.sleep(0.04)
                continue

            stream_kind = (self.video.mode or "").split(":")[-1] or "color"
            is_ir = stream_kind == "ir"
            # Never color-balance the frame that feeds MOG2 — interleaved
            # raw/balanced frames look like perpetual feeder motion.
            # Measure ambient light only from real RGB frames
            if not is_ir:
                self.light.measure(frame, is_ir=False)
                if self.light.probing:
                    self.light.note_probe_sample()

            # Decide night using brightness + clock (+ force bands)
            night = self.light.decide(
                clock_night=clock_night,
                hour=hour,
                currently_night=self._night,
                now=now,
            )
            # While probing, stay on color; after probe apply decision
            if self.light.probing:
                # keep prefer_ir false until probe ends
                if self.detector:
                    self.detector.set_night_mode(self._night)
            else:
                reason = "light+clock" if self.light.cfg.enabled else "clock"
                self._apply_schedule(night, reason=reason)
            # Keep audio event policy in sync with light-based night
            self.audio.set_night_override(self._night)

            t_loop0 = time.perf_counter()
            depth = self.video.latest_depth()
            dets, zoom = self.detector.process(frame, depth=depth)
            # Occasional depth preview for the live folder (fun / debug)
            thumb = getattr(self.detector, "_depth_thumb", None)
            if thumb is not None and int(now) % 3 == 0 and getattr(self, "_last_depth_jpg_t", 0) < now - 2.5:
                try:
                    live = self.settings.abs("data/live")
                    live.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(live / "depth.jpg"), thumb)
                    self._last_depth_jpg_t = now
                except Exception:
                    pass
            # Live JPEG is owned by _live_encode_loop (never blocked by export/YOLO)
            if zoom is not None:
                # Dashboard zoom: keep small for laptop Wi‑Fi
                zshow = _downscale(zoom, 480) if max(zoom.shape[:2]) > 480 else zoom
                okz, bufz = cv2.imencode(
                    ".jpg", zshow, [int(cv2.IMWRITE_JPEG_QUALITY), 70]
                )
                if okz:
                    self._zoom_jpeg = bufz.tobytes()
                    self._last_zoom_t = now
                # Rate-limit + hard-cap zoom buffer (was 90×800px BGR every tick → OOM)
                # Sparse zoom buffer — multi-viewer + export must not hold dozens of BGR crops
                z_interval = 0.28 if self._mem_pressure or self.multi_viewer_busy() else 0.18
                if (now - self._zoom_buf_t) >= z_interval:
                    self._zoom_buf_t = now
                    store = _compact_zoom(zoom)
                    if store is not None:
                        self._zoom_buf.append(store)
                    cap = 6 if self._mem_pressure else (8 if self.multi_viewer_busy() else 12)
                    if len(self._zoom_buf) > cap:
                        self._zoom_buf = self._zoom_buf[-cap:]
            else:
                # No valid bird/target: show gentle center crop (not a sticky false zoom)
                if (
                    self._zoom_jpeg is None
                    or (now - getattr(self, "_last_zoom_t", 0)) > 1.5
                ):
                    idle = _center_crop(frame, 0.40)
                    # Label idle so it's obvious we're not locked on a false bird
                    cv2.putText(
                        idle,
                        "idle view",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (180, 220, 180),
                        2,
                        cv2.LINE_AA,
                    )
                    okz, bufz = cv2.imencode(
                        ".jpg", idle, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
                    )
                    if okz:
                        self._zoom_jpeg = bufz.tobytes()
                        self._last_zoom_t = now

            conf_th = float(self.settings.vision.confidence)
            birds = [
                d
                for d in dets
                if d.label == "bird"
                and d.conf >= conf_th
                and _plausible_feeder_bird(d, frame.shape[1], frame.shape[0])
            ]
            feeder_m = [d for d in dets if d.label == "feeder_motion"]
            feeder_d = [d for d in dets if d.label == "feeder_depth"]
            depth_may_arm = bool(
                getattr(
                    getattr(self.settings.vision, "depth", None),
                    "arm",
                    False,
                )
            )
            # Day: only real birds arm clips (never motion/leaves)
            motion = [
                d
                for d in dets
                if d.label == "motion"
                and (d.x2 - d.x1) * (d.y2 - d.y1)
                >= (
                    self.settings.vision.night_ir.motion_min_area
                    if night
                    else self.settings.vision.motion_min_area
                )
            ]
            yolo_ready = self.detector._session is not None

            # Night motion only on real IR (never dark RGB or mid-probe flashes)
            on_true_ir = is_ir and not self.light.probing
            if (
                night
                and self.settings.vision.night_ir.record_all_motion
                and on_true_ir
            ):
                # Night: compact IR motion only (birds/animals). Filter glare already
                # applied in detector; require higher confidence motion blobs.
                night_motion = [
                    d
                    for d in motion
                    if d.conf >= 0.40
                    and (d.x2 - d.x1) * (d.y2 - d.y1)
                    >= float(self.settings.vision.night_ir.motion_min_area)
                ]
                triggers = night_motion or birds
                min_pres = float(self.settings.vision.night_ir.min_presence_sec)
                label_hold = "night_motion"
                cooldown = max(self._clip_cooldown, 35.0)
            elif night and not on_true_ir:
                # Policy night but still RGB (probe / mode switch) — do not arm
                triggers = []
                min_pres = 99.0
                label_hold = "night_wait_ir"
                cooldown = self._clip_cooldown
            else:
                # Day: YOLO bird only. Motion/depth on the red bottle caused
                # empty feeder_sip clips every ~15s. Depth+motion may confirm
                # a sip only when BOTH fire and depth.arm is on.
                allow_motion = bool(
                    getattr(self.settings.vision, "arm_on_feeder_motion", False)
                )
                triggers = list(birds)
                if (
                    not triggers
                    and allow_motion
                    and depth_may_arm
                    and feeder_d
                    and feeder_m
                ):
                    triggers = list(feeder_d)
                if not triggers and not yolo_ready:
                    triggers = []
                min_pres = float(
                    getattr(self.settings.vision, "min_presence_sec", 0.18)
                    if getattr(self.settings.vision, "hummingbird_mode", True)
                    else 0.50
                )
                if any(d.label == "bird" for d in triggers):
                    label_hold = "bird_sighting"
                elif any(d.label == "feeder_depth" for d in triggers):
                    label_hold = "feeder_depth"
                else:
                    label_hold = "feeder_sip"
                zone_cd = float(
                    getattr(self.settings.vision, "zone_cooldown_sec", 5.0)
                )
                cooldown = max(self._clip_cooldown, zone_cd)
                if self._mem_pressure or self.multi_viewer_busy():
                    cooldown = max(cooldown, 12.0)

            if triggers:
                miss = 0
                conf_hold = float(max(triggers, key=lambda d: d.conf).conf)
                # Stamp "seen" for birds, feeder sips, and night motion
                if any(
                    d.label in ("bird", "motion", "feeder_motion", "feeder_depth")
                    for d in triggers
                ):
                    self._last_vision_bird_t = now
                zone_name = self._trigger_zone_name(triggers, frame.shape[1], frame.shape[0])
                if not self._presence:
                    self._presence = True
                    self._presence_since = now
                    if self.closeup:
                        self.closeup.set_hot(True)
                    log.info(
                        "Presence (%s): bird conf=%.2f box=%.0fx%.0f",
                        "night" if night else "day",
                        conf_hold,
                        triggers[0].w,
                        triggers[0].h,
                    )
                clip_cfg = self.settings.vision.clip
                post = float(getattr(clip_cfg, "post_roll_sec", 10.0))
                extend = float(getattr(clip_cfg, "extend_sec", 8.0))
                max_visit = float(getattr(clip_cfg, "max_visit_sec", 18.0))
                if night:
                    max_visit = min(max_visit, 16.0)
                if self._mem_pressure or self.multi_viewer_busy():
                    max_visit = min(max_visit, 12.0)
                # Arm clip on first sustained presence
                zone_ready = (
                    now - float(self._last_clip_zone.get(zone_name, 0.0))
                ) >= float(getattr(self.settings.vision, "zone_cooldown_sec", 5.0))
                if (
                    self._presence_since
                    and (now - self._presence_since) >= min_pres
                    and self._clip_armed_until is None
                    and (now - self._last_clip_t) >= cooldown
                    and zone_ready
                ):
                    self._clip_anchor_t = self._presence_since
                    self._clip_post_sec = post
                    self._clip_armed_until = now + post
                    self._last_clip_zone[zone_name] = now
                    # Snapshot now — stills-only export used to grab empty post-roll
                    try:
                        self._arm_still = _downscale(frame, 1280)
                    except Exception:
                        self._arm_still = None
                    # Native crop from the 1080p frame (not the 640 HUD zoom)
                    try:
                        birds_arm = [d for d in triggers if d.label == "bird"]
                        best_arm = max(
                            birds_arm or triggers,
                            key=lambda d: d.conf,
                        )
                        native = self.detector.zoom_from_frame(
                            frame, best_arm, live=False
                        )
                        self._arm_zoom = native if native is not None else zoom
                    except Exception:
                        self._arm_zoom = zoom
                    log.info(
                        "Clip armed: pre=%.0fs base_post=%.0fs max_visit=%.0fs "
                        "conf=%.2f zone=%s label=%s",
                        self.settings.vision.clip.pre_roll_sec,
                        post,
                        max_visit,
                        conf_hold,
                        zone_name,
                        label_hold,
                    )
                # Bird still in frame → keep recording (extend end, hard-capped)
                elif self._clip_armed_until is not None and self._clip_anchor_t:
                    new_end = now + extend
                    hard_end = self._clip_anchor_t + max_visit
                    if new_end > self._clip_armed_until:
                        prev = self._clip_armed_until
                        self._clip_armed_until = min(new_end, hard_end)
                        self._clip_post_sec = max(
                            self._clip_post_sec,
                            self._clip_armed_until - self._clip_anchor_t,
                        )
                        if self._clip_armed_until > prev + 0.5:
                            log.info(
                                "Clip extended → %.0fs total (bird still present conf=%.2f)",
                                self._clip_armed_until - self._clip_anchor_t,
                                conf_hold,
                            )
            else:
                # Once armed, keep the window even if YOLO loses the bird briefly
                if self._clip_armed_until is not None:
                    miss = 0
                else:
                    miss += 1
                    # Day: allow brief YOLO dropouts (hummingbirds are tiny/fast)
                    clear_after = 18 if night else 40
                    if miss > clear_after:
                        self._presence = False
                        self._presence_since = None

            # Under memory pressure, force-finalize early so export frees buffers
            if (
                self._mem_pressure
                and self._clip_armed_until is not None
                and self._clip_anchor_t is not None
            ):
                # Allow at least ~8s visit, then cut short of max_visit
                if (now - self._clip_anchor_t) >= 10.0:
                    self._clip_armed_until = min(self._clip_armed_until, now + 0.05)

            # Finalize: queue export on worker — never block vision/live encode
            if self._clip_armed_until is not None and now >= self._clip_armed_until:
                anchor = self._clip_anchor_t or now
                post = float(getattr(self, "_clip_post_sec", None) or 12.0)
                # Cap export window to ring duration so we never request impossible spans
                ring_sec = float(
                    getattr(self.settings.buffers.video, "duration_sec", 52.0) or 52.0
                )
                pre = float(self.settings.vision.clip.pre_roll_sec)
                post = min(post, max(4.0, ring_sec - pre - 1.0))
                zoom_snap = list(self._zoom_buf or [])[:12]
                if self._arm_zoom is not None:
                    zoom_snap = [self._arm_zoom] + zoom_snap
                arm_still = self._arm_still
                self._arm_still = None
                self._arm_zoom = None
                conf_snap = conf_hold
                label_snap = label_hold
                night_snap = night
                with self._export_q_lock:
                    job = (
                        anchor,
                        conf_snap,
                        label_snap,
                        night_snap,
                        post,
                        zoom_snap,
                        arm_still,
                    )
                    # Keep last 2 pending exports (was 1 — second sip deleted the first)
                    self._export_q = (self._export_q + [job])[-2:]
                self._last_clip_t = now
                self._clip_armed_until = None
                self._clip_anchor_t = None
                self._zoom_buf = []
                self._presence = False
                self._presence_since = None

            # Pace: only sleep remaining budget after work (stay snappy when busy)
            # Multi-viewer: yield GIL more often so HTTP stays responsive on Wi‑Fi
            work_ms = (time.perf_counter() - t_loop0) * 1000.0
            if self._mem_pressure:
                budget = 0.10
            elif self.multi_viewer_busy() and not self._presence:
                budget = 0.08
            elif self.multi_viewer_busy() and self._presence:
                budget = 0.04
            elif temp is not None and temp > 82:
                budget = 0.10
            elif temp is not None and temp > 75:
                budget = 0.06
            elif self._presence:
                budget = 0.025
            else:
                budget = 0.035
            sleep_s = max(0.0, budget - work_ms / 1000.0)
            if int(now) % 90 == 0 and getattr(self, "_last_gc_t", 0) < now - 80:
                self._last_gc_t = now
                try:
                    import gc

                    gc.collect()
                except Exception:
                    pass
            if sleep_s > 0:
                time.sleep(sleep_s)

    def _closeup_vision_loop(self) -> None:
        """Throttled YOLO on the C922 sip ROI + optional micro-focus hunt."""
        from birdwatch.uvc_capture import roi_pixels, sharpness_of

        assert self.closeup is not None
        log.info("Close-up vision loop started")
        while not self._stop.is_set():
            cu = self.closeup
            cfg = self.settings.vision.closeup
            if not cfg.detect or not cu.live or self.detector is None:
                time.sleep(0.4)
                continue
            if self._night:
                cu.set_dets([])
                cu.set_hot(False)
                time.sleep(0.8)
                continue
            now = time.time()
            hot = bool(self._presence or self._closeup_presence)
            period = float(
                cfg.detect_every_sec_hot if hot else cfg.detect_every_sec
            )
            frame = cu.latest_bgr()
            if frame is None:
                time.sleep(0.08)
                continue
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = roi_pixels(frame.shape, list(cfg.focus_roi or []))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                time.sleep(period)
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            motion = 0.0
            if self._closeup_prev_gray is not None and self._closeup_prev_gray.shape == small.shape:
                motion = float(np.mean(cv2.absdiff(small, self._closeup_prev_gray)))
            self._closeup_prev_gray = small
            run_yolo = hot or motion >= 4.5
            # Heartbeat even when idle so a perched bird still gets a box
            last = getattr(self, "_closeup_last_yolo_t", 0.0)
            if now - last >= max(1.1, period * 3):
                run_yolo = True
            birds: list = []
            if run_yolo:
                self._closeup_last_yolo_t = now
                try:
                    local = self.detector.detect_birds_in(
                        crop, conf_th=float(cfg.confidence or 0.20)
                    )
                except Exception:
                    local = []
                for d in local:
                    birds.append(
                        Detection(
                            x1=d.x1 + x1,
                            y1=d.y1 + y1,
                            x2=d.x2 + x1,
                            y2=d.y2 + y1,
                            conf=d.conf,
                            label="bird",
                        )
                    )
            cu.set_dets(birds)
            if birds:
                best = max(birds, key=lambda d: d.conf)
                portrait = cu.crop_detection(frame, best)
                if portrait is not None:
                    cu.push_portrait(portrait, now)
                if not self._closeup_presence:
                    self._closeup_presence = True
                    self._closeup_presence_since = now
                    log.info(
                        "Close-up bird conf=%.2f box=%.0fx%.0f",
                        best.conf,
                        best.w,
                        best.h,
                    )
                hovered = (
                    self._closeup_presence_since is not None
                    and (now - self._closeup_presence_since) >= 0.55
                )
                if (
                    cfg.hunt_on_bird
                    and hovered
                    and (now - self._closeup_last_hunt_t) > 8.0
                    and cu.status_dict().get("focus_state") == "locked"
                ):
                    box = [
                        best.x1 / w,
                        best.y1 / h,
                        max(0.04, best.w / w),
                        max(0.04, best.h / h),
                    ]
                    self._closeup_last_hunt_t = now
                    try:
                        cu.hunt_around(box)
                    except Exception:
                        log.debug("closeup hunt failed", exc_info=True)
                # Close-up-only stills if Kinect did not arm this visit
                if (
                    hovered
                    and self._clip_armed_until is None
                    and not self._presence
                    and (now - self._last_clip_t) > 12.0
                    and (now - self._closeup_last_only_t) > 14.0
                    and not self._mem_pressure
                ):
                    self._closeup_last_only_t = now
                    try:
                        self._emit_closeup_stills(now, float(best.conf))
                    except Exception:
                        log.exception("closeup-only stills failed")
            else:
                if self._closeup_presence and (
                    self._closeup_presence_since is None
                    or now - self._closeup_presence_since > 1.2
                ):
                    # Require a short miss streak so a single empty infer doesn't drop
                    miss = getattr(self, "_closeup_miss", 0) + 1
                    self._closeup_miss = miss
                    if miss >= 4:
                        self._closeup_presence = False
                        self._closeup_presence_since = None
                        self._closeup_miss = 0
            if birds:
                self._closeup_miss = 0
            cu.set_hot(bool(self._presence or self._closeup_presence))
            # ROI sharpness for HUD while idle
            if not birds:
                try:
                    cu._focus_sharp = sharpness_of(frame, list(cfg.focus_roi or []))
                except Exception:
                    pass
            slept = 0.0
            while slept < period and not self._stop.is_set():
                time.sleep(0.04)
                slept += 0.04

    def _emit_closeup_stills(self, now: float, conf: float) -> None:
        """Stills-only gallery event when the C922 saw a bird and Kinect did not arm."""
        if not self.closeup:
            return
        still_dir = self.settings.abs(self.settings.paths.clips) / "stills"
        ts = datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S")
        portraits = self.closeup.take_portraits()
        cfg = self.settings.vision.closeup
        t0 = now - 2.5
        t1 = now + 0.4
        paths = self.closeup.save_visit_stills(
            still_dir,
            stem=f"closeup_sighting_{ts}",
            start_t=t0,
            end_t=t1,
            count=int(cfg.stills_count or 3),
            quality=int(
                getattr(self.settings.vision.clip, "still_jpeg_quality", 95) or 95
            ),
            root=self.settings.root,
            portraits=portraits,
        )
        if not paths:
            return
        bird_paths = [p for p in paths if "_bird_" in p and "_raw" not in p]
        vrel = None
        if getattr(cfg, "record_video", True) and not self._mem_pressure:
            try:
                vdir = self.settings.abs(self.settings.paths.clips) / "video"
                vrel = self.closeup.save_visit_video(
                    vdir,
                    stem=f"closeup_sighting_{ts}",
                    start_t=t0,
                    end_t=t1,
                    root=self.settings.root,
                )
            except Exception:
                log.debug("closeup-only video failed", exc_info=True)
        meta = {
            "type": "video_clip" if vrel else "still",
            "label": "closeup_sighting",
            "trigger": "closeup_presence",
            "created": datetime.now().isoformat(timespec="seconds"),
            "start_t": t0,
            "end_t": t1,
            "duration_sec": max(0.4, t1 - t0),
            "confidence": round(float(conf), 4),
            "still": bird_paths[0] if bird_paths else paths[0],
            "closeup": bird_paths[0] if bird_paths else paths[0],
            "closeup_gallery": paths,
            "closeup_video": vrel,
            "video": vrel,
            "zoom": bird_paths[0] if bird_paths else paths[0],
            "zoom_gallery": bird_paths or paths[:3],
            "seen_on_camera": True,
            "night": bool(self._night),
            "stream": "closeup",
            "taxa": "bird",
        }
        self._add_gallery(meta)
        log.info("Close-up sighting saved %d stills conf=%.2f", len(paths), conf)

    def _export_worker(self) -> None:
        """Serialize clip exports off the vision thread so live feed never freezes."""
        while not self._stop.is_set():
            job = None
            with self._export_q_lock:
                if self._export_q:
                    job = self._export_q.pop(0)
            if job is None:
                time.sleep(0.05)
                continue
            if len(job) >= 7:
                anchor, conf, label, night, post, zoom_frames, arm_still = job[:7]
            else:
                anchor, conf, label, night, post, zoom_frames = job[:6]
                arm_still = None
            if not self._export_sem.acquire(timeout=0.5):
                # Put back if someone else holds (shouldn't) and retry
                with self._export_q_lock:
                    self._export_q.insert(0, job)
                time.sleep(0.2)
                continue
            try:
                self._emit_av_clip(
                    anchor,
                    conf,
                    label,
                    night=night,
                    post=post,
                    zoom_frames=zoom_frames,
                    arm_still=arm_still,
                )
            except Exception:
                log.exception("background export failed")
            finally:
                # Drop job-held zooms and encourage reclaim after multi‑GB export peaks
                try:
                    del zoom_frames
                except Exception:
                    pass
                try:
                    import gc

                    gc.collect()
                    import ctypes

                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
                self._export_sem.release()

    def note_viewer_hit(self) -> None:
        """Call from HTTP live/status handlers — multi-user load estimate."""
        now = time.time()
        with self._viewer_lock:
            self._viewer_hits.append(now)
            # keep ~15s window
            cutoff = now - 15.0
            self._viewer_hits = [t for t in self._viewer_hits if t >= cutoff]

    def mjpeg_client_enter(self) -> bool:
        """
        Register an MJPEG stream. Returns False if at capacity (caller should 503).
        Cap keeps 2 phones + 1 laptop from saturating encode/Wi‑Fi/RAM.
        """
        with self._viewer_lock:
            if self._mjpeg_clients >= 3:
                return False
            self._mjpeg_clients += 1
            return True

    def mjpeg_client_leave(self) -> None:
        with self._viewer_lock:
            self._mjpeg_clients = max(0, self._mjpeg_clients - 1)

    def multi_viewer_busy(self) -> bool:
        """True when 2+ recent clients or any MJPEG stream — shed export work."""
        with self._viewer_lock:
            return self._mjpeg_clients >= 1 or len(self._viewer_hits) >= 4

    def viewer_stats(self) -> dict:
        # Must not call multi_viewer_busy() while holding lock (Lock is not reentrant).
        with self._viewer_lock:
            mjpeg = self._mjpeg_clients
            recent = len(self._viewer_hits)
        return {
            "mjpeg_streams": mjpeg,
            "recent_hits_15s": recent,
            "busy": mjpeg >= 1 or recent >= 4,
        }

    def _live_encode_loop(self) -> None:
        """
        Independent live JPEG encoder — Frigate-style + multi-viewer shed.

        Critical: must NOT share the vision/export critical path.
        """
        last = 0.0
        n = 0
        t0 = time.time()
        while not self._stop.is_set():
            now = time.time()
            busy = self.multi_viewer_busy()
            # Slower encode under multi-viewer / pressure — saves CPU for capture+HTTP
            if self._mem_pressure:
                period = 1.2
            elif busy and not self._presence:
                period = 1.0  # ~1 fps idle with viewers
            elif busy and self._presence:
                period = 0.35  # ~3 fps bird + multi-viewer
            elif self._presence:
                period = 0.22
            else:
                period = 0.90
            if now - last < period:
                time.sleep(0.02)
                continue
            last = now
            frame = self.video.latest_bgr()
            if frame is None:
                time.sleep(0.05)
                continue
            try:
                stream_kind = (self.video.mode or "").split(":")[-1] or "color"
                # Smaller when multi-viewer (Wi‑Fi + encode budget)
                if self._mem_pressure or busy:
                    max_edge = 480
                elif self._presence:
                    max_edge = 560
                else:
                    max_edge = 480
                frame = _downscale(frame, max_edge)
                if (
                    stream_kind != "ir"
                    and not self._mem_pressure
                    and self._presence
                    and not busy
                ):
                    try:
                        from birdwatch.image_enhance import outdoor_balance

                        frame = outdoor_balance(frame, strength=0.40)
                    except Exception:
                        pass
                dets = []
                if self.detector is not None:
                    dets = getattr(self.detector, "_last_dets", []) or []
                    src_hw = getattr(self.detector, "_last_frame_hw", None)
                    ann = self.detector.annotate(frame, dets, src_hw=src_hw)
                else:
                    ann = frame
                stream = (self.video.mode or "").split(":")[-1] or (
                    "ir" if self._night else "color"
                )
                tag = "IR" if stream == "ir" else "RGB"
                cv2.putText(
                    ann,
                    f"{tag}  {self.video.fps:.0f}fps · "
                    f"{'night' if self._night else 'day'}"
                    f"{' · PRESENCE' if self._presence else ''}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (80, 220, 255) if stream == "ir" else (80, 255, 120),
                    2,
                    cv2.LINE_AA,
                )
                q = 42 if (busy or self._mem_pressure) else (48 if self._presence else 44)
                ok, buf = cv2.imencode(
                    ".jpg",
                    ann,
                    [int(cv2.IMWRITE_JPEG_QUALITY), q],
                )
                if ok:
                    self._live_jpeg_ann = buf.tobytes()
                    self._annotated_jpeg = self._live_jpeg_ann
                    self._live_jpeg_raw = self._live_jpeg_ann
                n += 1
                if now - t0 >= 1.0:
                    self._live_encode_fps = n / max(0.001, now - t0)
                    n = 0
                    t0 = now
            except Exception:
                log.debug("live encode loop failed", exc_info=True)
                time.sleep(0.05)

    def live_jpeg(
        self,
        annotated: bool = True,
        *,
        max_w: int = 720,
        quality: int = 62,
    ) -> bytes | None:
        """
        Serve pre-encoded live JPEG from the live-encode thread.

        Avoids 1080p copy+annotate+encode on every HTTP poll (that made the
        dashboard feel non-live and stole CPU from detection).
        """
        if annotated and self._live_jpeg_ann:
            return self._live_jpeg_ann
        if not annotated and self._live_jpeg_raw:
            return self._live_jpeg_raw
        if self._annotated_jpeg:
            return self._annotated_jpeg
        # Fallback only if encoder hasn't produced yet
        frame = self.video.latest_bgr()
        if frame is None:
            return self.video.latest_jpeg()
        try:
            mw = int(max(320, min(1280, max_w)))
            q = int(max(35, min(90, quality)))
            ok, buf = cv2.imencode(
                ".jpg",
                _downscale(frame, mw),
                [int(cv2.IMWRITE_JPEG_QUALITY), q],
            )
            if ok:
                return buf.tobytes()
        except Exception:
            log.exception("live_jpeg encode failed")
        return self.video.latest_jpeg()

    def live_closeup_jpeg(self) -> bytes | None:
        """Pre-encoded close-up JPEG (already flipped/rotated on the capture thread)."""
        if not self.closeup:
            return None
        return self.closeup.latest_jpeg()

    def _trigger_zone_name(self, triggers: list, w: int, h: int) -> str:
        """Which feeder ROI contains the strongest trigger (for per-zone cooldown)."""
        if not triggers or w <= 0 or h <= 0:
            return "frame"
        best = max(triggers, key=lambda d: d.conf)
        cx, cy = best.cx, best.cy
        rois = getattr(self.settings.vision, "feeder_rois", None)
        if rois is None or not getattr(rois, "enabled", False):
            return "frame"
        for z in getattr(rois, "zones", []) or []:
            box = list(getattr(z, "box", None) or [])
            if len(box) < 4:
                continue
            x, y, bw, bh = [float(v) for v in box[:4]]
            if x * w <= cx <= (x + bw) * w and y * h <= cy <= (y + bh) * h:
                return str(getattr(z, "name", "feeder") or "feeder")
        return "frame"

    def _emit_av_clip(
        self,
        anchor_t: float,
        conf: float,
        label: str,
        *,
        night: bool,
        post: float | None = None,
        zoom_frames: list | None = None,
        arm_still: np.ndarray | None = None,
    ) -> None:
        pre = self.settings.vision.clip.pre_roll_sec
        # Use the job's post-roll — do not read/write shared _clip_post_sec
        post = float(
            post
            if post is not None
            else getattr(self, "_clip_post_sec", None)
            or self.settings.vision.clip.post_roll_sec
        )
        ring_sec = float(
            getattr(self.settings.buffers.video, "duration_sec", 52.0) or 52.0
        )
        post = min(float(post), max(4.0, ring_sec - float(pre) - 1.0))
        start = anchor_t - pre
        end = anchor_t + post
        # Dashboard-first export policy:
        # Multi-frame BGR decode + mp4/ffmpeg was climbing to 6–7GB + full swap
        # within minutes and froze Wi‑Fi dashboards (phones/laptops). Prefer
        # stills + audio; only encode a thin video when host is calm.
        busy = self._mem_pressure or self.multi_viewer_busy()
        rss_now = _read_self_rss_mb() or 0.0
        # Stills-only unless RSS is comfortably low (prevents thrash recurrence)
        allow_video = (not busy) and rss_now < 2200.0
        frames: list = []
        clip_cfg = getattr(self.settings.vision, "clip", None)
        portrait_side = int(getattr(clip_cfg, "portrait_side", 1920) or 1920)
        portrait_n = int(getattr(clip_cfg, "portrait_frames", 4) or 4)
        if allow_video:
            mf, ms = (20, 560)
            frames = self.video.window_frames(start, end, max_frames=mf, max_side=ms)
            if len(frames) < 3:
                frames = self.video.window_frames(
                    start - 1.0, end + 1.0, max_frames=mf, max_side=ms
                )
            if len(frames) < 3:
                allow_video = False
        if not allow_video:
            # Prefer the arm-time snapshot (bird is in frame), not empty post-roll
            stills = self.video.window_frames(
                max(start, anchor_t - 0.25),
                min(end, anchor_t + 0.6),
                max_frames=4,
                max_side=min(1280, portrait_side),
            )
            if arm_still is not None:
                stills = [(anchor_t, arm_still)] + list(stills)
            frames = stills
        # A few full-res frames just for hummingbird portraits (video stays thin)
        portrait_frames: list = []
        try:
            portrait_frames = self.video.window_frames(
                max(start, anchor_t - 0.35),
                min(end, anchor_t + 0.9),
                max_frames=max(2, min(portrait_n, 6)),
                max_side=min(1920, max(960, portrait_side)),
            )
        except Exception:
            portrait_frames = []
        if arm_still is not None:
            portrait_frames = [(anchor_t, arm_still)] + list(portrait_frames)
        audio = self.audio.samples_window(start, end)
        zoom_use = list(zoom_frames or [])[: (3 if not allow_video else 6)]
        if self.detector is not None and portrait_frames and not self._mem_pressure:
            try:
                harvested = self.detector.harvest_zooms(
                    portrait_frames,
                    max_samples=min(6, len(portrait_frames)),
                    min_conf=0.22,
                )
                if harvested:
                    zoom_use = (harvested + zoom_use)[:8]
                    log.info("Portrait harvest %d native zooms", len(harvested))
            except Exception:
                log.debug("portrait harvest failed", exc_info=True)
        del portrait_frames
        bird_hits: list[dict] = []
        peak_rms = 0.0
        if audio is not None and getattr(audio, "size", 0):
            try:
                if audio.ndim > 1 and audio.shape[1] > 2:
                    from birdwatch.pnw import best_channel_mono

                    mono = best_channel_mono(
                        audio, int(self.settings.buffers.audio.sample_rate)
                    ).astype(np.float64)
                else:
                    mono = audio.astype(np.float64)
                    if mono.ndim > 1:
                        mono = mono.mean(axis=1)
                peak_rms = float(np.sqrt(np.mean(np.square(mono))))
                clf = getattr(self.audio, "classifier", None)
                if clf is not None and not self._mem_pressure:
                    sr_use = int(self.settings.buffers.audio.sample_rate)
                    if (
                        getattr(self.audio, "_ext_live", False)
                        and getattr(self.audio, "_ext_cfg", None) is not None
                    ):
                        sr_use = int(
                            getattr(self.audio._ext_cfg, "sample_rate", 0) or sr_use
                        )
                    hits = clf.classify_mono(
                        mono.astype(np.float32),
                        sr_use,
                    )
                    for h in hits[:5]:
                        bird_hits.append(
                            {
                                "species": h.species,
                                "scientific": getattr(h, "scientific", "") or "",
                                "confidence": round(float(h.confidence), 4),
                                "kind": getattr(h, "kind", "bird"),
                                "is_bird": bool(getattr(h, "is_bird", True)),
                            }
                        )
            except Exception:
                log.debug("vision-clip audio classify failed", exc_info=True)
        want_spec = allow_video and not self._mem_pressure
        audio_sr = int(self.settings.buffers.audio.sample_rate)
        if (
            getattr(self.audio, "_ext_live", False)
            and getattr(self.audio, "_ext_cfg", None) is not None
        ):
            audio_sr = int(getattr(self.audio._ext_cfg, "sample_rate", 0) or audio_sr)
        meta = export_synced_event(
            self.settings,
            frames=frames,
            audio=audio,
            audio_sr=audio_sr,
            start_t=start,
            end_t=end,
            label=label,
            trigger="night_ir_motion" if night else "vision_presence",
            conf=conf,
            peak_rms=peak_rms,
            bird_hits=bird_hits or None,
            zoom_frames=zoom_use or None,
            save_spectrogram_flag=want_spec,
            n_fft=int(self.settings.night_audio.spectrogram_n_fft or 4096),
            hop=self.settings.night_audio.spectrogram_hop,
            write_video=allow_video and len(frames) >= 3,
        )
        if meta is not None and not allow_video:
            meta["video_export"] = "stills_only"
        del frames, audio, zoom_use
        if meta:
            meta["night"] = night
            if bird_hits:
                top = bird_hits[0]
                try:
                    from birdwatch.pnw import infer_taxa

                    meta["taxa"] = infer_taxa(
                        str(top.get("species") or ""),
                        str(top.get("scientific") or ""),
                        kind=str(top.get("kind") or ""),
                    )
                except Exception:
                    meta["taxa"] = top.get("kind")
            elif label in ("bird_sighting", "feeder_sip"):
                meta["taxa"] = "bird"
            # Actual hardware stream at capture time (not just policy night flag)
            stream_now = (self.video.mode or "").split(":")[-1] or (
                "ir" if night else "color"
            )
            meta["stream"] = stream_now
            meta["pre_roll_sec"] = pre
            meta["post_roll_sec"] = post
            meta["seen_on_camera"] = True
            meta["video_skipped"] = None
            # Logitech close-up stills for the same visit window
            cu = getattr(self.settings.vision, "closeup", None)
            if (
                self.closeup
                and self.closeup.live
                and cu is not None
                and getattr(cu, "attach_stills", True)
            ):
                try:
                    still_dir = self.settings.abs(self.settings.paths.clips) / "stills"
                    ts = datetime.fromtimestamp(start).strftime("%Y%m%d_%H%M%S")
                    safe = "".join(
                        c if c.isalnum() or c in "-_" else "_" for c in label
                    )[:60]
                    n_stills = int(getattr(cu, "stills_count", 3) or 3)
                    portraits = self.closeup.take_portraits()
                    paths = self.closeup.save_visit_stills(
                        still_dir,
                        stem=f"{safe}_{ts}_closeup",
                        start_t=start,
                        end_t=end,
                        count=n_stills,
                        quality=int(
                            getattr(self.settings.vision.clip, "still_jpeg_quality", 95)
                            or 95
                        ),
                        root=self.settings.root,
                        portraits=portraits,
                    )
                    if paths:
                        birds = [p for p in paths if "_bird_" in p and "_raw" not in p]
                        meta["closeup"] = birds[0] if birds else paths[0]
                        meta["closeup_gallery"] = paths
                        if birds and not meta.get("zoom"):
                            meta["zoom"] = birds[0]
                    if getattr(cu, "record_video", True) and not self._mem_pressure:
                        try:
                            vdir = self.settings.abs(self.settings.paths.clips) / "video"
                            vrel = self.closeup.save_visit_video(
                                vdir,
                                stem=f"{safe}_{ts}_closeup",
                                start_t=start,
                                end_t=end,
                                root=self.settings.root,
                            )
                            if vrel:
                                meta["closeup_video"] = vrel
                                wav_rel = meta.get("wav")
                                if wav_rel:
                                    try:
                                        from birdwatch.media_web import make_review_mp4

                                        mux_out = vdir / f"{safe}_{ts}_closeup_av.mp4"
                                        mux = make_review_mp4(
                                            self.settings.root / vrel,
                                            self.settings.root / str(wav_rel),
                                            mux_out,
                                            max_height=720,
                                            crf=int(getattr(cu, "video_crf", 18) or 18),
                                        )
                                        if mux:
                                            meta["closeup_av"] = str(
                                                mux.relative_to(self.settings.root)
                                            )
                                    except Exception:
                                        log.debug(
                                            "closeup av mux failed", exc_info=True
                                        )
                        except Exception:
                            log.debug("closeup visit video failed", exc_info=True)
                except Exception:
                    log.debug("closeup visit stills failed", exc_info=True)
            # Vision clips are camera-confirmed; still shelf if audio is pure non-bird
            if getattr(self.settings.audio_events, "shelf_nonbirds", True):
                try:
                    from birdwatch.shelf import maybe_shelf_event

                    meta = maybe_shelf_event(self.settings, meta)
                except Exception:
                    log.exception("shelf failed on vision clip")
            self._add_gallery(meta)

    def _add_gallery(self, item: dict) -> None:
        """Insert or merge into gallery. One tile per shared audio/video file set."""
        log_row: dict | None = None
        log_kind = "new"
        with self._gallery_lock:
            for idx, existing in enumerate(self._gallery):
                if items_overlap(existing, item):
                    before_type = existing.get("type")
                    before_mux = existing.get("av_mux")
                    merged = merge_items(existing, item)
                    del self._gallery[idx]
                    self._gallery.insert(0, merged)
                    # Log only when media upgraded (audio → av) — not every field touch
                    if (merged.get("type") == "av_event" and before_type != "av_event") or (
                        merged.get("av_mux") and not before_mux
                    ):
                        log_row, log_kind = merged, "update"
                    else:
                        # Still persist shelf/seen flags even on silent merge
                        log_row, log_kind = merged, "update"
                    break
            else:
                self._gallery.insert(0, item)
                self._gallery = dedupe_items(self._gallery)[:500]
                log_row, log_kind = item, "new"
        # Invalidate dashboard gallery caches for multi-user Wi‑Fi clients
        with self._gallery_lock:
            self._gallery_version += 1
        if log_row is not None:
            self._persist_detection_meta(log_row)
            self._append_event_log(log_row, kind=log_kind)
            # Index into SQLite + library folders (non-fatal)
            try:
                # Shelved non-birds: index DB but do not pollute by_species bird library
                organize = not bool(log_row.get("shelved"))
                self.catalog.upsert_event(log_row, organize=organize)
            except Exception:
                log.exception("catalog upsert failed")

    def _persist_detection_meta(self, item: dict) -> None:
        """
        Rewrite detection JSON so shelved / seen_on_camera survive restarts.

        Writes a sidecar named from the wav/video stem — no directory scan
        (scanning 3k+ JSON files on every event blocked HTTP).
        """
        try:
            det_root = self.settings.abs(self.settings.paths.detections)
            stem = None
            for key in ("wav", "video", "av_mux", "still"):
                rel = item.get(key)
                if rel:
                    stem = Path(str(rel)).stem
                    # strip common suffixes so wav/video share one sidecar
                    for suf in ("_web", "_av", "_zoom", "_spec"):
                        if stem.endswith(suf):
                            stem = stem[: -len(suf)]
                    break
            if not stem:
                safe = "".join(
                    c if c.isalnum() or c in "-_" else "_"
                    for c in str(item.get("label") or "event")
                )[:48]
                ts = (item.get("created") or datetime.now().isoformat()).replace(
                    ":", ""
                ).replace("-", "")[:15]
                stem = f"{safe}_{ts}"
            sub = (
                "av"
                if item.get("video") and item.get("wav")
                else ("video" if item.get("video") else "audio")
            )
            d = det_root / sub
            d.mkdir(parents=True, exist_ok=True)
            target = d / f"{stem}.json"
            old: dict = {}
            if target.is_file():
                try:
                    with open(target, encoding="utf-8") as f:
                        old = json.load(f)
                except Exception:
                    old = {}
            old.update(item)
            with open(target, "w", encoding="utf-8") as f:
                json.dump(old, f, indent=2, default=str)
        except Exception:
            log.debug("persist detection meta failed", exc_info=True)

    def _append_event_log(self, item: dict, *, kind: str = "new") -> None:
        try:
            path = self.settings.root / "data" / "events.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "created": item.get("created"),
                "type": item.get("type"),
                "label": item.get("label"),
                "trigger": item.get("trigger"),
                "night": item.get("night"),
                "duration_sec": item.get("duration_sec"),
                "peak_rms": item.get("peak_rms"),
                "confidence": item.get("confidence"),
                "bird_hits": item.get("bird_hits"),
                "wav": item.get("wav"),
                "video": item.get("video"),
                "av_mux": item.get("av_mux"),
                "seen_on_camera": item.get("seen_on_camera"),
                "video_skipped": item.get("video_skipped"),
                "shelved": item.get("shelved"),
                "shelf_reason": item.get("shelf_reason"),
                "mic": item.get("mic"),
                "taxa": item.get("taxa"),
                "log_kind": kind,
            }
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, separators=(",", ":"), default=str) + "\n")
        except Exception:
            log.exception("events.jsonl append failed")

    def _load_existing_gallery(self) -> None:
        seen_rows: list[dict[str, Any]] = []
        other_rows: list[dict[str, Any]] = []
        for sub in ("video", "av", "audio"):  # video first for Seen tab
            d = self.settings.abs(self.settings.paths.detections) / sub
            if not d.exists():
                continue
            cap = 500 if sub in ("video", "av") else 300
            for p in sorted(d.glob("*.json"), reverse=True)[:cap]:
                try:
                    with open(p, encoding="utf-8") as f:
                        row = json.load(f)
                    if _is_seen_event(row):
                        row["seen_on_camera"] = True
                        seen_rows.append(row)
                    else:
                        other_rows.append(row)
                except Exception:
                    continue
        # Pin seen clips at front so filters always find them (dedupe may re-order)
        seen_d = dedupe_items(seen_rows)[:220]
        other_d = dedupe_items(other_rows)[:400]
        # Dedupe others against seen keys without losing seen-first order
        seen_keys = set()
        for it in seen_d:
            for k in ("wav", "video", "av_mux"):
                if it.get(k):
                    seen_keys.add(str(it[k]))
        other_f = []
        for it in other_d:
            if any(str(it.get(k) or "") in seen_keys for k in ("wav", "video", "av_mux")):
                continue
            other_f.append(it)
        self._gallery = (seen_d + other_f)[:520]

    def _maybe_update_mem_pressure(self, now: float) -> None:
        """
        Detect host memory pressure so we can shed work before HTTP freezes.

        systemd MemoryHigh=7G + full swap was the hang symptom: process kept
        allocating, kernel throttled, event loop starved. Soft throttle first.
        """
        if now - self._last_mem_check_t < 1.5:
            return
        self._last_mem_check_t = now
        rss_mb = _read_self_rss_mb()
        if rss_mb is None:
            return
        # Multi-viewer: trip pressure earlier so export stays thin for phones/laptops
        busy = self.multi_viewer_busy()
        hard = 2800 if busy else 3000
        soft = 2200 if busy else 2500
        clear = 1800 if busy else 2000
        was = self._mem_pressure
        if rss_mb >= hard:
            self._mem_pressure = True
            if len(self._zoom_buf) > 3:
                self._zoom_buf = self._zoom_buf[-3:]
            if int(now) % 12 < 2:
                try:
                    import gc

                    gc.collect()
                    # Return free pages to OS (helps after export spikes / thrash)
                    import ctypes

                    libc = ctypes.CDLL("libc.so.6")
                    libc.malloc_trim(0)
                except Exception:
                    pass
        elif rss_mb >= soft:
            self._mem_pressure = True
            if len(self._zoom_buf) > 6:
                self._zoom_buf = self._zoom_buf[-6:]
        elif rss_mb < clear:
            self._mem_pressure = False
        if self._mem_pressure and not was:
            log.warning(
                "Memory pressure ON (RSS≈%.0fMB viewers=%s) — shedding load",
                rss_mb,
                self.viewer_stats(),
            )
        elif was and not self._mem_pressure:
            log.info("Memory pressure OFF (RSS≈%.0fMB)", rss_mb)


def _plausible_feeder_bird(d, frame_w: int, frame_h: int) -> bool:
    """Drop the hanging bottle and speckle boxes that were arming empty sips."""
    w = float(d.w)
    h = float(d.h)
    if frame_w <= 0 or frame_h <= 0:
        return False
    area = w * h
    frame_area = float(frame_w * frame_h)
    if min(w, h) < 12:
        return False
    if area < 220 or area > frame_area * 0.012:
        return False
    # Tall body in the upper feeder = the red reservoir, not a hummer at the ports
    if h > w * 1.25 and h > 90 and (d.cy / frame_h) < 0.42:
        return False
    return True


def _compact_zoom(zoom: np.ndarray | None) -> np.ndarray | None:
    """Store a compact copy for visit gallery (max long-edge 360)."""
    if zoom is None or getattr(zoom, "size", 0) == 0:
        return None
    try:
        h, w = zoom.shape[:2]
        m = max(h, w)
        if m > 360:
            scale = 360.0 / m
            zoom = cv2.resize(
                zoom,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        # Contiguous copy so live buffer does not alias vision temps
        return np.ascontiguousarray(zoom)
    except Exception:
        return None


def _read_self_rss_mb() -> float | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    # kB
                    return float(line.split()[1]) / 1024.0
    except Exception:
        return None
    return None


def _is_seen_event(i: dict) -> bool:
    """Camera-confirmed capture (vision or flagged seen)."""
    if i.get("seen_on_camera"):
        return True
    trig = str(i.get("trigger") or "")
    if trig in ("vision_presence", "night_ir_motion"):
        return True
    lab = str(i.get("label") or "")
    if lab.startswith("bird_sighting") or lab.startswith("night_motion"):
        return True
    if lab == "night_motion" or lab == "bird_sighting":
        return True
    return False


def _downscale(bgr: np.ndarray, max_w: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w <= max_w:
        return bgr
    scale = max_w / w
    return cv2.resize(bgr, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)


def _center_crop(bgr: np.ndarray, frac: float = 0.45) -> np.ndarray:
    h, w = bgr.shape[:2]
    side = int(min(h, w) * frac)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    crop = bgr[y1 : y1 + side, x1 : x1 + side]
    if crop.size == 0:
        return bgr
    # Upscale for readability on dashboard
    return cv2.resize(crop, (480, 480), interpolation=cv2.INTER_AREA)


def _read_cpu_temp() -> float | None:
    bases = list(Path("/sys/class/thermal").glob("thermal_zone*"))
    temps = []
    for z in bases:
        try:
            temps.append(int((z / "temp").read_text().strip()) / 1000.0)
        except Exception:
            continue
    return max(temps) if temps else None
