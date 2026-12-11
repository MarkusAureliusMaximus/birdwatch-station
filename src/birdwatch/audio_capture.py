"""Kinect mic-array capture: ring buffer, day/night event policy, bird audio filter."""

from __future__ import annotations

import json
import logging
import select
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from birdwatch.bird_audio import BirdAudioClassifier
from birdwatch.config import Settings
from birdwatch.media_web import write_archive_wav, write_web_wav
from birdwatch.ring_buffer import AudioRingBuffer
from birdwatch.spectrogram import save_spectrogram

log = logging.getLogger(__name__)

EventCallback = Callable[[dict], None]


def _is_night(hour: int, start: int, end: int) -> bool:
    if start == end:
        return True
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def _resample_int32(arr: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or arr.size == 0:
        return arr
    n_in = arr.shape[0]
    n_out = max(1, int(round(n_in * sr_out / sr_in)))
    x = np.linspace(0.0, 1.0, n_in, endpoint=False)
    xi = np.linspace(0.0, 1.0, n_out, endpoint=False)
    out = np.zeros((n_out, arr.shape[1]), dtype=np.int32)
    for c in range(arr.shape[1]):
        out[:, c] = np.interp(xi, x, arr[:, c].astype(np.float64)).astype(np.int32)
    return out


class AudioStation:
    """
    Always-on audio:
      - ring buffer for pre/post roll clips
      - night: ALL RMS blips only (optional continuous archive OFF by default)
      - day: RMS blips only kept if BirdNET/heuristic says bird
      - video is never continuous — only event/motion clips from the ring buffer
      - callbacks include full meta for synced A/V export
    """

    def __init__(self, settings: Settings, on_event: EventCallback | None = None) -> None:
        self.cfg = settings
        self.ac = settings.buffers.audio
        self.night = settings.night_audio
        self.audio_ai = settings.audio_events
        self.on_event = on_event
        self.ring = AudioRingBuffer(
            sample_rate=self.ac.sample_rate,
            channels=self.ac.channels,
            duration_sec=self.ac.duration_sec,
            dtype=np.int32 if self.ac.dtype == "int32" else np.float32,
        )
        models_dir = Path(self.cfg.paths.models)
        if not models_dir.is_absolute():
            models_dir = Path(self.cfg.root) / models_dir
        self.classifier = BirdAudioClassifier(
            confidence=self.audio_ai.bird_confidence,
            lat=self.audio_ai.lat,
            lon=self.audio_ai.lon,
            allow_spectral_day=bool(
                getattr(self.audio_ai, "allow_spectral_day", False)
            ),
            yamnet_enabled=bool(getattr(self.audio_ai, "yamnet_enabled", True)),
            yamnet_reject_thr=float(
                getattr(self.audio_ai, "yamnet_reject_thr", 0.22)
            ),
            models_dir=models_dir,
        )
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._archive_start: float | None = None
        self._archive_frames: list[np.ndarray] = []
        self._in_event = False
        self._event_start: float | None = None
        self._event_peak_rms = 0.0
        self._noise_floor = 1e-4  # adaptive outdoor floor
        # Per-source event machines so analog + Kinect can overlap
        self._src_state: dict[str, dict] = {
            "kinect": {"in": False, "start": None, "peak": 0.0},
            "analog": {"in": False, "start": None, "peak": 0.0},
        }
        self._recent_final: list[tuple[float, float, str]] = []
        self._recent_triggers: list[tuple[float, float, str]] = []
        ext = getattr(self.ac, "external", None)
        self._ext_cfg = ext
        self._ext_ring: AudioRingBuffer | None = None
        self._ext_thread: threading.Thread | None = None
        self._ext_live = False
        self._ext_rms = 0.0
        self._ext_band_rms = 0.0
        self._ext_floor = 4e-4
        self._ext_band_floor = 2e-4
        self._ext_events = bool(
            ext and getattr(ext, "enabled", False) and getattr(ext, "events", True)
        )
        self._ext_exclusive = bool(
            ext and getattr(ext, "enabled", False) and getattr(ext, "exclusive", False)
        )
        if ext and getattr(ext, "enabled", False):
            self._ext_ring = AudioRingBuffer(
                sample_rate=int(ext.sample_rate or self.ac.sample_rate),
                channels=int(ext.channels or 2),
                duration_sec=float(ext.duration_sec or 90.0),
                dtype=np.int32,
            )
        self._last_stats = {
            "rms": 0.0,
            "night": False,
            "filled_sec": 0.0,
            "device": self.ac.device,
            "xruns": 0,
            "bird_backend": self.classifier.backend,
            "last_bird": None,
            "events_day": 0,
            "events_night": 0,
            "events_rejected_day": 0,
            "backend": "none",
            "live": False,
            "last_write_age_ms": None,
            "noise_floor": 1e-4,
            "event_threshold": float(self.night.event_rms_threshold),
            "external": {
                "enabled": bool(getattr(ext, "enabled", False)) if ext else False,
                "live": False,
                "rms": 0.0,
                "device": getattr(ext, "device", "") if ext else "",
                "source": getattr(ext, "input_source", "") if ext else "",
            },
        }
        self._stats_lock = threading.Lock()
        self._events: list[dict] = []
        self._events_lock = threading.Lock()
        self._class_q: list[tuple] = []
        self._class_lock = threading.Lock()
        self._class_thread: threading.Thread | None = None
        self._last_write_t = 0.0
        self._last_heartbeat = 0.0
        # When set by station light scheduler, overrides wall-clock night
        self._night_override: bool | None = None

    def set_night_override(self, night: bool | None) -> None:
        """None = use wall clock; True/False = force night/day policy for events."""
        self._night_override = night

    @property
    def stats(self) -> dict:
        with self._stats_lock:
            s = dict(self._last_stats)
        s["filled_sec"] = self.ring.filled_seconds
        if self._last_write_t > 0:
            s["last_write_age_ms"] = round((time.time() - self._last_write_t) * 1000)
            s["live"] = s["last_write_age_ms"] < 500
        else:
            s["live"] = False
            s["last_write_age_ms"] = None
        ext = dict(s.get("external") or {})
        ext["live"] = bool(self._ext_live)
        ext["rms"] = float(self._ext_rms)
        ext["band_rms"] = float(self._ext_band_rms)
        ext["events"] = bool(self._ext_events and self._ext_live)
        ext["exclusive"] = bool(self._ext_exclusive)
        s["external"] = ext
        return s

    def recent_events(self, limit: int = 50) -> list[dict]:
        with self._events_lock:
            return list(reversed(self._events[-limit:]))

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="audio-capture", daemon=True)
        self._thread.start()
        self._class_thread = threading.Thread(
            target=self._classify_loop, name="audio-classify", daemon=True
        )
        self._class_thread.start()
        if self._ext_ring is not None:
            self._setup_analog_mixer()
            self._ext_thread = threading.Thread(
                target=self._run_external, name="audio-external", daemon=True
            )
            self._ext_thread.start()
        log.info(
            "Audio capture started on %s (bird backend=%s, external=%s)",
            self.ac.device,
            self.classifier.backend,
            getattr(self._ext_cfg, "device", None) if self._ext_ring else "off",
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._class_thread:
            self._class_thread.join(timeout=5)
        if self._ext_thread:
            self._ext_thread.join(timeout=3)
        self._flush_archive()
        log.info("Audio capture stopped")

    def clip_window(
        self,
        start_t: float,
        end_t: float,
        label: str = "sync",
        kind: str = "audio_event",
        peak_rms: float = 0.0,
        bird_hits: list | None = None,
        trigger: str = "manual",
    ) -> dict | None:
        """Extract ring window and save; returns gallery meta dict."""
        pre = self.night.pre_roll_sec
        post = self.night.post_roll_sec
        samples = self.ring.read_window(start_t - pre, end_t + post)
        if samples.size == 0:
            samples, end = self.ring.read_last_seconds(
                min(self.night.max_event_sec, (end_t - start_t) + pre + post)
            )
            end_t = end
            start_t = end_t - samples.shape[0] / self.ac.sample_rate
        if samples.size == 0:
            return None
        return self._save_clip(
            samples,
            start_t - pre if samples.size else start_t,
            end_t + post if samples.size else end_t,
            label=label,
            kind=kind,
            peak_rms=peak_rms,
            bird_hits=bird_hits,
            trigger=trigger,
        )

    def clip_last(self, seconds: float, label: str = "manual") -> Path | None:
        samples, end_t = self.ring.read_last_seconds(seconds)
        if samples.size == 0:
            return None
        meta = self._save_clip(
            samples,
            end_t - seconds,
            end_t,
            label=label,
            kind="manual",
            trigger="manual",
        )
        if not meta:
            return None
        return self.cfg.root / meta["wav"]

    def samples_window(self, start_t: float, end_t: float) -> np.ndarray:
        # Prefer the analog jack when it is live — wider band than Kinect 16 kHz
        if self._ext_ring is not None and self._ext_live:
            ext = self._ext_ring.read_window(start_t, end_t)
            if ext.size:
                return ext
        return self.ring.read_window(start_t, end_t)

    def _setup_analog_mixer(self) -> None:
        """Unmute the front-jack capture path (ALC3234 / OptiPlex 3070)."""
        cfg = self._ext_cfg
        if cfg is None:
            return
        src = str(getattr(cfg, "input_source", "") or "Headphone Mic")
        pct = int(getattr(cfg, "capture_pct", 55) or 55)
        boost = int(getattr(cfg, "boost", 2) or 0)
        boost = max(0, min(3, boost))
        cmds = [
            ["amixer", "-c", "0", "-q", "sset", "Capture,0", f"{pct}%", "unmute"],
            ["amixer", "-c", "0", "-q", "sset", "Input Source,0", src],
        ]
        boost_ctl = (
            "Headphone Mic Boost" if "headphone" in src.lower() else "Headset Mic Boost"
        )
        cmds.append(["amixer", "-c", "0", "-q", "sset", boost_ctl, str(boost)])
        for cmd in cmds:
            try:
                subprocess.run(cmd, check=False, capture_output=True, timeout=3)
            except Exception:
                log.debug("amixer failed: %s", cmd)
        log.info("Analog mixer: source=%s capture=%s%% boost=%s", src, pct, boost)

    def _run_external(self) -> None:
        """Always-on arecord of the front analog jack."""
        cfg = self._ext_cfg
        if cfg is None or self._ext_ring is None:
            return
        time.sleep(2.4)  # let Kinect USB settle first
        alsa_dev = str(cfg.device or "plughw:0,0")
        rate = int(cfg.sample_rate or 48000)
        ch = int(cfg.channels or 2)
        cmd = [
            "arecord",
            "-D",
            alsa_dev,
            "-f",
            "S32_LE",
            "-r",
            str(rate),
            "-c",
            str(ch),
            "-t",
            "raw",
            "-q",
        ]
        while not self._stop.is_set():
            try:
                self._arecord_external_loop(cmd, rate, ch, alsa_dev)
            except Exception:
                log.exception("external analog capture failed")
            self._ext_live = False
            if self._stop.is_set():
                break
            log.warning("external analog stream ended — reconnect in 1.5s")
            time.sleep(1.5)

    def _arecord_external_loop(
        self, cmd: list[str], rate: int, ch: int, alsa_dev: str
    ) -> None:
        frames = max(512, int(rate * 0.05))
        frame_bytes = frames * ch * 4
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
            )
        except FileNotFoundError:
            log.error("arecord not found for analog jack")
            time.sleep(5)
            return
        assert proc.stdout is not None
        log.info("Analog jack via arecord @ %d Hz %dch device=%s", rate, ch, alsa_dev)
        with self._stats_lock:
            ext = dict(self._last_stats.get("external") or {})
            ext["device"] = alsa_dev
            ext["enabled"] = True
            self._last_stats["external"] = ext
        stall = 0
        buf = bytearray()
        try:
            while not self._stop.is_set():
                r, _, _ = select.select([proc.stdout], [], [], 0.5)
                if not r:
                    stall += 1
                    if stall >= 6:
                        log.warning("analog arecord stalled — restarting")
                        break
                    if proc.poll() is not None:
                        break
                    continue
                chunk = proc.stdout.read(frame_bytes)
                if not chunk:
                    if proc.poll() is not None:
                        break
                    stall += 1
                    if stall >= 6:
                        break
                    continue
                stall = 0
                buf.extend(chunk)
                while len(buf) >= frame_bytes:
                    raw = bytes(buf[:frame_bytes])
                    del buf[:frame_bytes]
                    n = len(raw) // (ch * 4)
                    if n == 0:
                        continue
                    arr = np.frombuffer(raw, dtype=np.int32, count=n * ch).copy()
                    arr = arr.reshape(n, ch)
                    now = time.time()
                    if self._ext_ring is not None:
                        self._ext_ring.write(arr, end_time=now)
                    self._process_block(arr, now, source="analog")
        finally:
            self._ext_live = False
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                if proc.stderr:
                    proc.stderr.close()
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _run(self) -> None:
        # Wait for Kinect video/USB to settle, then keep reconnecting forever.
        time.sleep(2.0)
        attempt = 0
        while not self._stop.is_set():
            attempt += 1
            ok = False
            try:
                # arecord is most reliable with concurrent freenect USB use
                ok = self._run_arecord()
                if not ok and not self._stop.is_set():
                    log.warning("arecord failed (attempt %s); trying sounddevice", attempt)
                    ok = self._run_sounddevice()
            except Exception:
                log.exception("audio capture attempt %s failed", attempt)
                ok = False
            with self._stats_lock:
                self._last_stats["live"] = False
            if self._stop.is_set():
                break
            log.warning("audio stream ended (attempt %s) — reconnect in 1.5s", attempt)
            time.sleep(1.5)

    def _alsa_device(self) -> str:
        dev = self.ac.device
        if isinstance(dev, str) and dev.isdigit():
            return "plughw:1,0"
        if isinstance(dev, str) and dev.lower() in ("auto", "kinect", ""):
            return "plughw:1,0"
        if isinstance(dev, str) and dev.startswith("hw:"):
            return "plug" + dev  # hw:1,0 → plughw:1,0
        if isinstance(dev, str) and ("hw:" in dev or "plughw:" in dev):
            return dev
        return "plughw:1,0"

    def _run_arecord(self) -> bool:
        alsa_dev = self._alsa_device()
        # Prefer configured rate; fall back to native 16 kHz if needed
        rates: list[int] = []
        for r in (int(self.ac.sample_rate), 16000):
            if r not in rates:
                rates.append(r)
        for rate in rates:
            cmd = [
                "arecord",
                "-D",
                alsa_dev,
                "-f",
                "S32_LE",
                "-r",
                str(rate),
                "-c",
                str(self.ac.channels),
                "-t",
                "raw",
                "-q",
            ]
            if self._arecord_loop(cmd, rate, alsa_dev):
                return True
        log.error("arecord all rates failed on %s", alsa_dev)
        return False

    def _arecord_loop(self, cmd: list[str], rate: int, alsa_dev: str) -> bool:
        """Run one arecord session; return True if any data flowed."""
        frames = max(512, int(rate * 0.05))  # ~50 ms blocks
        frame_bytes = frames * self.ac.channels * 4
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except FileNotFoundError:
            log.error("arecord not found — install alsa-utils")
            return False
        assert proc.stdout is not None
        log.info("Audio via arecord @ %d Hz device=%s: %s", rate, alsa_dev, " ".join(cmd))
        with self._stats_lock:
            self._last_stats["device"] = alsa_dev
            self._last_stats["backend"] = f"arecord@{rate}"
        orig_sr = self.ac.sample_rate
        got_any = False
        stall_rounds = 0
        buf = bytearray()
        try:
            while not self._stop.is_set():
                # poll so we can reconnect if stream stalls under USB load
                r, _, _ = select.select([proc.stdout], [], [], 0.5)
                if not r:
                    stall_rounds += 1
                    if stall_rounds >= 6:  # ~3s with no data
                        log.warning("arecord stalled (~3s) — restarting stream")
                        break
                    # still alive?
                    if proc.poll() is not None:
                        err = ""
                        if proc.stderr:
                            err = proc.stderr.read().decode("utf-8", errors="replace")
                        log.error("arecord exited: %s", err.strip()[:300])
                        break
                    continue
                chunk = proc.stdout.read(frame_bytes)
                if not chunk:
                    if proc.poll() is not None:
                        err = ""
                        if proc.stderr:
                            err = proc.stderr.read().decode("utf-8", errors="replace")
                        log.error("arecord EOF: %s", err.strip()[:300])
                        break
                    stall_rounds += 1
                    if stall_rounds >= 6:
                        break
                    continue
                stall_rounds = 0
                buf.extend(chunk)
                # process whole frames only
                while len(buf) >= frame_bytes:
                    raw = bytes(buf[:frame_bytes])
                    del buf[:frame_bytes]
                    n = len(raw) // (self.ac.channels * 4)
                    if n == 0:
                        continue
                    arr = np.frombuffer(raw, dtype=np.int32, count=n * self.ac.channels).copy()
                    arr = arr.reshape(n, self.ac.channels)
                    if rate != orig_sr and rate > 0:
                        arr = _resample_int32(arr, rate, orig_sr)
                    now = time.time()
                    self.ring.write(arr, end_time=now)
                    self._process_block(arr, now)
                    got_any = True
            return got_any
        finally:
            # Always close pipes + reap process (FD leak → dashboard hang)
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                if proc.stderr:
                    proc.stderr.close()
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1)
                except Exception:
                    pass

    def _resolve_sd_device(self):
        try:
            import sounddevice as sd
        except Exception:
            return 5
        dev = self.ac.device
        if isinstance(dev, str) and dev.isdigit():
            dev = int(dev)
        if isinstance(dev, str) and dev.lower() in ("auto", "", "kinect"):
            dev = None
        try:
            matches: list[tuple[int, str]] = []
            for i, info in enumerate(sd.query_devices()):
                name = str(info.get("name", ""))
                if info.get("max_input_channels", 0) < 4:
                    continue
                if "NUI" in name or "Xbox" in name or "Kinect" in name:
                    matches.append((i, name))
            if matches:
                for i, name in matches:
                    low = name.lower()
                    if "pulse" in low or "pipewire" in low or "alsa_input" in low:
                        log.info("Resolved Kinect audio device %s (%s)", i, name)
                        return i
                i, name = matches[0]
                log.info("Resolved Kinect audio device %s (%s)", i, name)
                return i
        except Exception:
            log.exception("Device query failed")
        return dev if dev is not None else 5

    def _run_sounddevice(self) -> bool:
        try:
            import sounddevice as sd
        except Exception as e:
            log.error("sounddevice unavailable: %s", e)
            return False

        blocksize = max(256, int(self.ac.sample_rate * 0.1))
        device = self._resolve_sd_device()
        candidates = [device]
        if device != 5:
            candidates.append(5)
        candidates.append("hw:1,0")
        last_err: Exception | None = None
        for cand in candidates:
            try:
                return self._sounddevice_loop(sd, cand, blocksize)
            except Exception as e:
                last_err = e
                log.warning("sounddevice device %r failed: %s", cand, e)
        if last_err:
            log.error("All sounddevice candidates failed: %s", last_err)
        return False

    def _sounddevice_loop(self, sd, device, blocksize: int) -> bool:
        got = False
        try:
            with sd.RawInputStream(
                samplerate=self.ac.sample_rate,
                channels=self.ac.channels,
                dtype="int32",
                blocksize=blocksize,
                device=device,
            ) as stream:
                log.info(
                    "Opened sounddevice %r @ %d Hz %d ch",
                    device,
                    self.ac.sample_rate,
                    self.ac.channels,
                )
                with self._stats_lock:
                    self._last_stats["device"] = str(device)
                    self._last_stats["backend"] = f"sounddevice:{device}"
                while not self._stop.is_set():
                    data, overflowed = stream.read(blocksize)
                    now = time.time()
                    if overflowed:
                        with self._stats_lock:
                            self._last_stats["xruns"] += 1
                    arr = np.frombuffer(data, dtype=np.int32).reshape(-1, self.ac.channels)
                    self.ring.write(arr, end_time=now)
                    self._process_block(arr, now)
                    got = True
        except Exception:
            if got:
                log.exception("Audio stream interrupted after data flowed")
                return True
            raise
        return got

    def _block_sr(self, source: str) -> int:
        if source == "analog" and self._ext_cfg is not None:
            return int(getattr(self._ext_cfg, "sample_rate", 0) or self.ac.sample_rate)
        return int(self.ac.sample_rate)

    def _process_block(
        self, arr: np.ndarray, now: float, *, source: str = "kinect"
    ) -> None:
        rms_abs = float(np.sqrt(np.mean((arr.astype(np.float64) / 2147483648.0) ** 2)))
        sr = self._block_sr(source)
        band_val = 0.0
        if source == "analog":
            self._ext_live = True
            self._ext_rms = rms_abs
            self._last_write_t = now
            try:
                from birdwatch.pnw import band_rms as _band_rms

                mono = arr.astype(np.float64).mean(axis=1) / 2147483648.0
                lo = float(getattr(self._ext_cfg, "band_lo_hz", 2000.0) or 2000.0)
                hi = float(getattr(self._ext_cfg, "band_hi_hz", 10000.0) or 10000.0)
                band_val = _band_rms(mono, sr, lo, hi)
                self._ext_band_rms = band_val
            except Exception:
                band_val = rms_abs
                self._ext_band_rms = rms_abs
        else:
            self._last_write_t = now
            # Legacy exclusive mode: analog owns events, Kinect only fills the ring
            if self._ext_exclusive and self._ext_events and self._ext_live:
                with self._stats_lock:
                    self._last_stats["rms"] = rms_abs
                return

        hour = datetime.fromtimestamp(now).hour
        if self._night_override is not None:
            night = bool(self._night_override)
        else:
            night = self.night.enabled and _is_night(
                hour, self.night.start_hour, self.night.end_hour
            )
        # Track noise floor (ignore loud spikes) for adaptive outdoor thresholds
        if source == "analog":
            if rms_abs < self._ext_floor * 3.0 or self._ext_floor < 1e-7:
                self._ext_floor = 0.992 * self._ext_floor + 0.008 * max(rms_abs, 1e-8)
            if band_val < self._ext_band_floor * 3.5 or self._ext_band_floor < 1e-7:
                self._ext_band_floor = 0.990 * self._ext_band_floor + 0.010 * max(
                    band_val, 1e-8
                )
            floor = self._ext_band_floor
        else:
            if rms_abs < self._noise_floor * 3.5 or self._noise_floor < 1e-7:
                self._noise_floor = 0.995 * self._noise_floor + 0.005 * max(rms_abs, 1e-8)
            floor = self._noise_floor
        thr_base = (
            float(self.night.event_rms_threshold)
            if night
            else float(self.audio_ai.day_rms_threshold)
        )
        if source == "analog":
            # Chip band (2–10 kHz): much lower than broadband hiss floor
            band_min = float(getattr(self._ext_cfg, "band_rms_min", 0.00040) or 0.00040)
            band_mult = float(getattr(self._ext_cfg, "band_floor_mult", 2.6) or 2.6)
            thr = max(thr_base, floor * band_mult, band_min)
            detect_val = band_val
        elif night:
            # Quiet outdoor: trigger a few× above floor so real sounds log
            thr = max(thr_base, floor * 3.2)
            thr = min(thr, max(thr_base * 4.0, 0.0025))
            detect_val = rms_abs
        else:
            # Day outdoor quiet birds (hummers/crows): close to noise floor
            # Cap thr so adaptive floor cannot silence the whole afternoon
            thr = max(thr_base, floor * 2.0)
            thr = min(thr, max(thr_base * 3.0, 0.00085))
            detect_val = rms_abs

        with self._stats_lock:
            if source == "kinect" or not self._ext_live:
                self._last_stats["rms"] = rms_abs
            self._last_stats["night"] = night
            self._last_stats["live"] = True
            if source == "kinect":
                self._last_stats["noise_floor"] = floor
                self._last_stats["event_threshold"] = thr
            else:
                self._last_stats["analog_band_rms"] = band_val
                self._last_stats["analog_threshold"] = thr

        # Periodic heartbeat so night logs show audio is alive even without blips
        if now - self._last_heartbeat >= 120.0:
            self._last_heartbeat = now
            with self._stats_lock:
                en = self._last_stats.get("events_night", 0)
                ed = self._last_stats.get("events_day", 0)
            log.info(
                "Audio heartbeat %s live=%s kinect_rms=%.5f analog=%.5f band=%.5f "
                "k_floor=%.5f k_thr=%.5f a_thr=%.5f filled=%.0fs events night=%s day=%s",
                "night" if night else "day",
                True,
                rms_abs if source == "kinect" else float(self._last_stats.get("rms") or 0),
                self._ext_rms,
                self._ext_band_rms,
                self._noise_floor,
                float(self._last_stats.get("event_threshold") or 0),
                float(self._last_stats.get("analog_threshold") or 0),
                self.ring.filled_seconds,
                en,
                ed,
            )

        if night and getattr(self.night, "continuous_archive", False) and source == "kinect":
            self._append_archive(arr, now)

        st = self._src_state.setdefault(
            source, {"in": False, "start": None, "peak": 0.0}
        )
        blk_sec = arr.shape[0] / float(sr or self.ac.sample_rate)
        if detect_val >= thr:
            if not st["in"]:
                st["in"] = True
                st["start"] = now - blk_sec
                st["peak"] = detect_val
            else:
                st["peak"] = max(float(st["peak"]), detect_val)
        elif st["in"] and st["start"] is not None:
            dur = now - float(st["start"])
            min_sec = float(self.night.min_event_sec)
            if not night:
                min_sec = min(min_sec, 0.16)
            if dur >= min_sec:
                self._queue_event(
                    float(st["start"]), now, float(st["peak"]), night, source
                )
            st["in"] = False
            st["start"] = None

        if (
            st["in"]
            and st["start"] is not None
            and (now - float(st["start"])) >= self.night.max_event_sec
        ):
            self._queue_event(
                float(st["start"]), now, float(st["peak"]), night, source
            )
            st["in"] = False
            st["start"] = None

        # Keep legacy flags in sync with Kinect (archive / old callers)
        if source == "kinect":
            self._in_event = bool(st["in"])
            self._event_start = st["start"]
            self._event_peak_rms = float(st["peak"] or 0.0)

    def _note_trigger(self, start_t: float, end_t: float, source: str) -> None:
        self._recent_triggers.append((start_t, end_t, source))
        if len(self._recent_triggers) > 40:
            self._recent_triggers = self._recent_triggers[-40:]

    def _other_mic_heard(self, start_t: float, end_t: float, source: str) -> bool:
        pad = 1.2
        for s, e, src in self._recent_triggers:
            if src == source:
                continue
            if min(end_t, e) - max(start_t, s) > -pad:
                return True
        return False

    def _overlap_saved(self, start_t: float, end_t: float) -> str | None:
        pad = 1.0
        for s, e, src in self._recent_final:
            if min(end_t, e) - max(start_t, s) > 0.12:
                return src
        return None

    def _queue_event(
        self,
        start_t: float,
        end_t: float,
        peak_rms: float,
        night: bool,
        source: str = "kinect",
    ) -> None:
        self._note_trigger(start_t, end_t, source)
        with self._class_lock:
            self._class_q.append((start_t, end_t, peak_rms, night, source))
            if len(self._class_q) > 32:
                self._class_q = self._class_q[-32:]

    def _classify_loop(self) -> None:
        while not self._stop.is_set():
            item = None
            with self._class_lock:
                if self._class_q:
                    item = self._class_q.pop(0)
            if item is None:
                time.sleep(0.05)
                continue
            start_t, end_t, peak_rms, night, source = (
                item if len(item) == 5 else (*item, "kinect")
            )
            # Wait only for remaining post-roll — do not sleep 3s per queued job
            wait = (end_t + float(self.night.post_roll_sec)) - time.time()
            if wait > 0:
                time.sleep(min(wait, float(self.night.post_roll_sec)))
            try:
                self._finalize_event(
                    start_t, end_t, peak_rms, night=night, source=source
                )
            except Exception:
                log.exception("finalize event failed")

    def _finalize_event(
        self,
        start_t: float,
        end_t: float,
        peak_rms: float,
        *,
        night: bool,
        source: str = "kinect",
    ) -> None:
        pre = self.night.pre_roll_sec
        post = self.night.post_roll_sec
        ring = (
            self._ext_ring
            if source == "analog" and self._ext_ring is not None
            else self.ring
        )
        samples = ring.read_window(start_t - pre, end_t + post)
        if samples.size == 0 and source == "analog" and self._ext_ring is not None:
            # analog window miss — try Kinect so we do not drop a real call
            samples = self.ring.read_window(start_t - pre, end_t + post)
            if samples.size:
                source = "kinect"
        if samples.size == 0:
            # Window left the ring — do not substitute "whatever is live now"
            log.info(
                "Drop stale audio event (window left ring) start=%.0f age=%.0fs src=%s",
                start_t,
                time.time() - end_t,
                source,
            )
            return

        # Dual-mic dedupe: if analog already saved this window, skip Kinect copy
        prev = self._overlap_saved(start_t, end_t)
        if prev is not None:
            if source == "kinect" and prev in ("analog", "both"):
                log.info("Skip kinect duplicate of analog event")
                return
            if source == "analog" and prev == "kinect":
                source = "both"

        sr_clip = (
            int(getattr(self._ext_cfg, "sample_rate", 0) or self.ac.sample_rate)
            if source in ("analog", "both") and self._ext_ring is not None
            else int(self.ac.sample_rate)
        )
        try:
            from birdwatch.pnw import best_channel_mono

            if samples.ndim == 2 and samples.shape[1] > 2:
                mono = best_channel_mono(samples, sr_clip).astype(np.float64)
            else:
                mono = samples.astype(np.float64).mean(axis=1)
        except Exception:
            mono = samples.astype(np.float64).mean(axis=1)
        try:
            from birdwatch.bird_audio import is_broadband_noise

            noisy, why = is_broadband_noise(mono, sr_clip)
        except Exception:
            noisy, why = False, ""
        if noisy:
            with self._stats_lock:
                self._last_stats["events_rejected_day"] = (
                    int(self._last_stats.get("events_rejected_day") or 0) + 1
                )
            log.info(
                "Drop wind/static (%s) rms=%.4f src=%s",
                why,
                peak_rms,
                source,
            )
            return
        bird_hits_meta: list[dict] = []
        is_bird = False
        hits: list = []
        label = "night_blip" if night else "day_sound"
        kind = "audio_event"
        trigger = "night_blip" if night else "day_blip"

        if self.audio_ai.enabled:
            is_bird, hits = self.classifier.is_bird_clip(mono, sr_clip)
            try:
                from birdwatch.pnw import detect_wing_buzz

                buzz, buzz_c, buzz_note = detect_wing_buzz(mono, sr_clip)
                if buzz:
                    from birdwatch.bird_audio import BirdSoundHit

                    hits = list(hits) + [
                        BirdSoundHit(
                            "wing buzz",
                            "",
                            float(buzz_c),
                            False,
                            "wing_buzz",
                        )
                    ]
                    log.info("Wing buzz in clip (%s)", buzz_note)
            except Exception:
                pass
            bird_hits_meta = [
                {
                    "species": h.species,
                    "scientific": h.scientific,
                    "confidence": round(h.confidence, 4),
                    "kind": getattr(h, "kind", "bird"),
                }
                for h in hits[:5]
            ]
            # Status "last bird" only for named birds we would keep (not spectral rejects)
            if hits and is_bird and hits[0].is_bird:
                top = hits[0]
                sp = top.species.lower()
                if not any(
                    x in sp
                    for x in ("spectral", "bird-like", "bird-call", "yamnet", "mechanical")
                ):
                    with self._stats_lock:
                        self._last_stats["last_bird"] = (
                            f"{top.species} {top.confidence:.2f}"
                        )

        if night:
            # Night: still keep all blips; upgrade label when bird
            if is_bird and bird_hits_meta and hits and hits[0].is_bird:
                trigger = "night_bird"
                species = bird_hits_meta[0]["species"].replace(" ", "_")[:40]
                label = f"night_{species}"
            else:
                label = "night_blip"
                trigger = "night_blip"
            with self._stats_lock:
                self._last_stats["events_night"] += 1
            with self._stats_lock:
                thr_log = float(self._last_stats.get("event_threshold") or 0)
            log.info(
                "Night audio event rms=%.5f thr≈%.5f bird=%s label=%s",
                peak_rms,
                thr_log,
                is_bird,
                label,
            )
        else:
            keep, keep_kind, keep_label = self._day_keep(
                is_bird,
                hits,
                bird_hits_meta,
                source=source,
                start_t=start_t,
                end_t=end_t,
                night=night,
            )
            if not keep:
                with self._stats_lock:
                    self._last_stats["events_rejected_day"] += 1
                log.info(
                    "Day blip rejected (%s) rms=%.4f hits=%s",
                    keep_kind or "not bird",
                    peak_rms,
                    bird_hits_meta[:2],
                )
                return
            if keep_label:
                label = keep_label
            elif is_bird and bird_hits_meta:
                species = bird_hits_meta[0]["species"].replace(" ", "_")[:40]
                label = f"bird_{species}"
            else:
                label = f"day_{keep_kind or 'sound'}"
            trigger = "day_bird" if keep_kind == "bird" else f"day_{keep_kind or 'sound'}"
            with self._stats_lock:
                self._last_stats["events_day"] += 1

        conf = float(bird_hits_meta[0]["confidence"]) if bird_hits_meta else 0.0
        meta = self._save_clip(
            samples,
            start_t - pre,
            end_t + post,
            label=label,
            kind=kind,
            peak_rms=peak_rms,
            bird_hits=bird_hits_meta,
            trigger=trigger,
            conf=conf,
            night=night,
            mic=source,
        )
        if meta:
            meta["mic"] = source
            if prev == "kinect" and source in ("analog", "both"):
                meta["mic"] = "both"
            self._recent_final.append((start_t, end_t, str(meta.get("mic") or source)))
            if len(self._recent_final) > 24:
                self._recent_final = self._recent_final[-24:]
        if meta and self.on_event:
            self.on_event(
                {
                    "type": meta.get("type", "audio_event"),
                    "meta": meta,
                    "path": str(self.cfg.root / meta["wav"]) if meta.get("wav") else None,
                    "start_t": start_t - pre,
                    "end_t": end_t + post,
                    "peak_rms": peak_rms,
                    "night": night,
                    "bird_hits": bird_hits_meta,
                    "trigger": trigger,
                    "confidence": conf,
                    "label": label,
                    "mic": source,
                }
            )

    def _day_keep(
        self,
        is_bird: bool,
        hits: list,
        bird_hits_meta: list[dict],
        *,
        source: str,
        start_t: float = 0.0,
        end_t: float = 0.0,
        night: bool = False,
    ) -> tuple[bool, str, str]:
        """
        Day save policy.

        Reject: dog / bark / speech / cough / human / door / mechanical.
        Keep: named local birds; extra-limital → review/exotic;
        wildlife (insect/amphibian/mammal); wing buzz;
        unknowns only when both mics agree (or night).
        """
        keep_mode = str(getattr(self.audio_ai, "day_keep", "") or "").lower()
        if keep_mode not in ("wildlife", "animals", "all"):
            keep_mode = "wildlife" if not getattr(self.audio_ai, "day_birds_only", True) else "birds"

        def _blob() -> str:
            parts = []
            for h in hits:
                parts.append(str(getattr(h, "species", "") or "").lower())
                parts.append(str(getattr(h, "kind", "") or "").lower())
            for h in bird_hits_meta:
                parts.append(str(h.get("species") or "").lower())
                parts.append(str(h.get("kind") or "").lower())
            return " ".join(parts)

        blob = _blob()
        reject_frags = (
            "dog",
            "bark",
            "bow-wow",
            "speech",
            "conversation",
            "cough",
            "throat",
            "sneeze",
            "laughter",
            "human",
            "door",
            "slam",
            "siren",
            "engine",
            "mechanical/rumble",
        )
        kinds = {
            str(getattr(h, "kind", "") or "").lower()
            for h in hits
        } | {
            str(h.get("kind") or "").lower() for h in bird_hits_meta
        }

        def _name_for(kind: str, default: str) -> str:
            for h in bird_hits_meta:
                if str(h.get("kind") or "") == kind:
                    return str(h.get("species") or default).replace(" ", "_")[:40]
            return default

        if any(x in blob for x in reject_frags) and not is_bird:
            if "wing_buzz" not in kinds:
                return False, "reject", ""

        if is_bird:
            return True, "bird", ""

        # Extra-limital names are almost always wrong IDs of hiss/speech.
        # Do not write them into the catalog as species or review clutter.
        if "exotic" in kinds:
            return False, "exotic-drop", ""

        # Wing buzz without a named bird is usually analog AM / hiss
        if "wing_buzz" in kinds:
            return False, "buzz-unconfirmed", ""

        # Spectral "high-pitch bird-like" on the analog jack is almost always hiss
        if any(
            x in blob
            for x in ("spectral", "bird-like", "bird-call", "high-pitch")
        ):
            return False, "spectral-static", ""

        if keep_mode == "birds":
            return False, "not bird", ""

        for taxa in ("insect", "amphibian", "mammal"):
            if taxa in kinds and not any(x in blob for x in ("dog", "bark", "cat", "meow")):
                name = _name_for(taxa, taxa)
                prefix = "animal" if taxa == "mammal" else taxa
                return True, taxa, f"{prefix}_{name}"

        # Unknown / unlabeled — do not save by day. Wildlife mode still keeps
        # named insects/amphibians/mammals above; hiss is not a species.
        if any(k in kinds for k in ("human", "mechanical")):
            return False, "reject", ""
        return False, "unknown-drop", ""

    def _append_archive(self, arr: np.ndarray, now: float) -> None:
        if not getattr(self.night, "continuous_archive", False):
            return
        chunk_sec = max(1, int(self.night.archive_chunk_minutes)) * 60
        if self._archive_start is None:
            self._archive_start = now
            self._archive_frames = []
        self._archive_frames.append(arr.copy())
        if now - self._archive_start >= chunk_sec:
            self._flush_archive()

    def _flush_archive(self) -> None:
        if not getattr(self.night, "continuous_archive", False):
            self._archive_frames = []
            self._archive_start = None
            return
        if not self._archive_frames or self._archive_start is None:
            self._archive_frames = []
            self._archive_start = None
            return
        samples = np.concatenate(self._archive_frames, axis=0)
        ts = datetime.fromtimestamp(self._archive_start).strftime("%Y%m%d_%H%M%S")
        out = self.cfg.abs(self.cfg.paths.recordings) / "night" / f"night_{ts}.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), samples, self.ac.sample_rate, subtype="PCM_32")
        log.info(
            "Night archive wrote %s (%.1fs) [continuous_archive=on]",
            out.name,
            samples.shape[0] / self.ac.sample_rate,
        )
        self._archive_frames = []
        self._archive_start = None

    def _save_clip(
        self,
        samples: np.ndarray,
        start_t: float,
        end_t: float,
        label: str,
        kind: str,
        peak_rms: float = 0.0,
        bird_hits: list | None = None,
        trigger: str = "",
        conf: float = 0.0,
        night: bool | None = None,
        mic: str = "kinect",
    ) -> dict | None:
        ts = datetime.fromtimestamp(max(start_t, 0)).strftime("%Y%m%d_%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:60]
        clip_dir = self.cfg.abs(self.cfg.paths.clips) / "audio"
        clip_dir.mkdir(parents=True, exist_ok=True)
        wav_path = clip_dir / f"{safe}_{ts}.wav"
        web_wav_path = clip_dir / f"{safe}_{ts}_web.wav"
        sr = (
            int(getattr(self._ext_cfg, "sample_rate", 0) or self.ac.sample_rate)
            if mic == "analog"
            else int(self.ac.sample_rate)
        )
        if not write_archive_wav(wav_path, samples, sr):
            return None
        web_wav = write_web_wav(web_wav_path, samples, sr)

        spec_path = None
        if self.night.save_spectrogram:
            spec_path = clip_dir / f"{safe}_{ts}_spec.png"
            try:
                mono = samples.astype(np.float64).mean(axis=1)
                save_spectrogram(
                    mono,
                    sr,
                    spec_path,
                    n_fft=self.night.spectrogram_n_fft,
                    hop=self.night.spectrogram_hop,
                    fmin=self.night.spec_fmin,
                    fmax=self.night.spec_fmax,
                    noise_percentile=self.night.spec_noise_percentile,
                    signal_percentile=self.night.spec_signal_percentile,
                    floor_margin_db=self.night.spec_floor_margin_db,
                    highpass_hz=self.night.spec_highpass_hz,
                    title=f"{label} · rms {peak_rms:.4f}",
                    dpi=int(getattr(self.night, "spectrogram_dpi", 200) or 200),
                    dual_panel=bool(getattr(self.night, "spec_dual_panel", True)),
                    bird_fmin=float(getattr(self.night, "spec_bird_fmin", 1200.0)),
                    bird_fmax=float(getattr(self.night, "spec_bird_fmax", 14000.0)),
                )
            except Exception:
                log.exception("Spectrogram failed")
                spec_path = None

        meta = {
            "type": kind,
            "label": label,
            "trigger": trigger,
            "wav": str(wav_path.relative_to(self.cfg.root)),
            "wav_web": str(web_wav.relative_to(self.cfg.root)) if web_wav else None,
            "spectrogram": str(spec_path.relative_to(self.cfg.root)) if spec_path else None,
            "start_t": start_t,
            "end_t": end_t,
            "duration_sec": samples.shape[0] / float(sr or self.ac.sample_rate),
            "mic": mic,
            "peak_rms": peak_rms,
            "confidence": conf,
            "bird_hits": bird_hits or [],
            "night": night,
            "channels": int(samples.shape[1]) if samples.ndim == 2 else 1,
            "sample_rate": (
                int(getattr(self._ext_cfg, "sample_rate", 0) or self.ac.sample_rate)
                if mic == "analog"
                else self.ac.sample_rate
            ),
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        with self._events_lock:
            self._events.append(meta)
            if len(self._events) > 500:
                self._events = self._events[-500:]
        det_dir = self.cfg.abs(self.cfg.paths.detections) / "audio"
        det_dir.mkdir(parents=True, exist_ok=True)
        with open(det_dir / f"{safe}_{ts}.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        # events.jsonl is written once by Station._add_gallery (avoids audio+av dupes)
        log.info(
            "Audio clip %s (%.2fs rms=%.4f bird=%s)",
            wav_path.name,
            meta["duration_sec"],
            peak_rms,
            bool(bird_hits),
        )
        return meta
