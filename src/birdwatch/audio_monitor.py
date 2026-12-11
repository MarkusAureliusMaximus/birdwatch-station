"""Live 4-channel mic array: levels, spectrum, waterfall, PCM listen."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from birdwatch.audio_capture import AudioStation

log = logging.getLogger(__name__)


class AudioMonitor:
    """Compute per-channel levels, spectra, and rolling waterfalls from the audio ring."""

    def __init__(
        self,
        audio: AudioStation,
        n_fft: int = 2048,
        waterfall_rows: int = 160,
        waterfall_bins: int = 192,
    ) -> None:
        self.audio = audio
        self.n_fft = n_fft
        self.waterfall_rows = waterfall_rows
        self.waterfall_bins = waterfall_bins
        self._lock = threading.Lock()
        self._latest: dict | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._listen_channel = -1
        self._listen_gain = 6.0  # outdoor Kinect is very quiet over LAN listen
        self._listen_agc = True
        self._waterfalls: list[deque] = []
        self._err_count = 0
        self._last_ring_t = 0.0
        self._stale_count = 0
        # rolling peak for relative level (adapts to outdoor noise floor)
        self._rel_floor = 1e-6
        self._rel_ceil = 1e-3
        self._frame_i = 0
        self._mix_waterfall: deque = deque(maxlen=waterfall_rows)
        self._listen_cursor = 0.0  # ring end-time of last PCM sent
        self._agc_level = 1e-3

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="audio-monitor", daemon=True)
        self._thread.start()
        log.info("Audio monitor started")

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def set_listen(self, channel: int = -1, gain: float = 6.0, agc: bool = True) -> None:
        self._listen_channel = int(channel)
        self._listen_gain = float(np.clip(gain, 0.1, 24.0))
        self._listen_agc = bool(agc)

    def snapshot(self, *, light: bool = True, meter_only: bool = False) -> dict | None:
        """
        light=True (default): mix-only payload for remote LAN UIs — much smaller JSON.
        meter_only=True: ~200B level bar for main dashboard (no waterfall/spectrum).
        light=False: include per-channel waterfalls (debug).
        """
        with self._lock:
            if self._latest is None:
                return None
            src = self._latest
            if meter_only:
                return {
                    "t": src.get("t"),
                    "ok": src.get("ok"),
                    "stale": src.get("stale"),
                    "mix_db": src.get("mix_db"),
                    "mix_level": src.get("mix_level"),
                    "mix_level_rel": src.get("mix_level_rel"),
                    "peak_hz": src.get("peak_hz"),
                    "events_night": src.get("events_night"),
                    "events_day": src.get("events_day"),
                }
            out: dict = {
                "t": src.get("t"),
                "ring_t": src.get("ring_t"),
                "ok": src.get("ok"),
                "stale": src.get("stale"),
                "sample_rate": src.get("sample_rate"),
                "channels": src.get("channels"),
                "mix_rms": src.get("mix_rms"),
                "mix_db": src.get("mix_db"),
                "mix_level": src.get("mix_level"),
                "mix_level_rel": src.get("mix_level_rel"),
                "peak_hz": src.get("peak_hz"),
                "filled_sec": src.get("filled_sec"),
                "backend": src.get("backend"),
                "device": src.get("device"),
                "noise_floor": src.get("noise_floor"),
                "event_threshold": src.get("event_threshold"),
                "events_night": src.get("events_night"),
                "note": src.get("note"),
                "listen_channel": src.get("listen_channel"),
                "listen_gain": src.get("listen_gain"),
                "levels": list(src.get("levels") or []),
                "waveform": list(src.get("waveform") or []) if not light else [],
            }
            ms = src.get("mix_spectrum")
            if ms:
                # Downsample bins for remote smoothness
                bins = list(ms.get("bins") or [])
                if light and len(bins) > 64:
                    step = max(1, len(bins) // 64)
                    bins = bins[::step][:64]
                out["mix_spectrum"] = {
                    "bins": bins,
                    "f_min": ms.get("f_min"),
                    "f_max": ms.get("f_max"),
                }
            mw = src.get("mix_waterfall") or {}
            rows = list(mw.get("rows") or [])
            if light:
                # Last 36 rows + coarser bins — enough for small UI, ~10–15KB not 50KB+
                rows = rows[-36:]
                slim = []
                for r in rows:
                    if len(r) > 64:
                        step = max(1, len(r) // 64)
                        slim.append(r[::step][:64])
                    else:
                        slim.append(r)
                rows = slim
            out["mix_waterfall"] = {
                "rows": rows,
                "f_min": mw.get("f_min"),
                "f_max": mw.get("f_max"),
                "n_bins": len(rows[0]) if rows else 0,
                "peak_hz": mw.get("peak_hz") or src.get("peak_hz"),
            }
            # Latest waterfall row only (for incremental client paint)
            if rows:
                out["wf_row"] = rows[-1]
            if not light:
                out["spectra"] = list(src.get("spectra") or [])
                out["waterfalls"] = [
                    {
                        "ch": w["ch"],
                        "rows": [list(r) for r in w["rows"]],
                        "f_min": w.get("f_min"),
                        "f_max": w.get("f_max"),
                        "n_bins": w.get("n_bins"),
                        "peak_hz": w.get("peak_hz"),
                    }
                    for w in (src.get("waterfalls") or [])
                ]
            return out

    def pcm_chunk(self, seconds: float = 0.12) -> tuple[bytes, int, int]:
        """
        Return mono s16le PCM for browser listen.
        Outdoor Kinect needs AGC; we also downsample to 24 kHz for lighter Wi‑Fi.
        """
        if getattr(self.audio, "_ext_live", False) and getattr(
            self.audio, "_ext_ring", None
        ) is not None:
            samples, end_t = self.audio._ext_ring.read_last_seconds(seconds)
        else:
            samples, end_t = self.audio.ring.read_last_seconds(seconds)
        if samples.size == 0:
            return b"", 24000, 1
        ch = self._listen_channel
        if ch < 0 or ch >= samples.shape[1]:
            mono = samples.astype(np.float64).mean(axis=1)
        else:
            mono = samples[:, ch].astype(np.float64)
        mono = mono / 2147483648.0
        # Soft high-pass-ish: remove DC
        mono = mono - float(np.mean(mono))
        peak = float(np.max(np.abs(mono)) + 1e-9)
        # AGC toward ~0.25 peak for audibility without blasting
        if self._listen_agc:
            self._agc_level = 0.92 * self._agc_level + 0.08 * peak
            agc_gain = 0.28 / max(self._agc_level, 1e-5)
            agc_gain = float(np.clip(agc_gain, 1.0, 40.0))
        else:
            agc_gain = 1.0
        gain = self._listen_gain * agc_gain
        mono = np.clip(mono * gain, -1.0, 1.0)
        # Soft limiter (tanh) — more natural than hard clip
        mono = np.tanh(mono * 1.2) / np.tanh(1.2)

        # Downsample 48k → 24k for browser (half bandwidth, still clear for birds)
        sr_in = int(self.audio.ac.sample_rate)
        sr_out = 24000 if sr_in >= 40000 else sr_in
        if sr_out != sr_in and len(mono) > 4:
            n_out = max(1, int(round(len(mono) * sr_out / sr_in)))
            xp = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
            xq = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            mono = np.interp(xq, xp, mono)

        pcm = (mono * 32767.0).astype(np.int16)
        self._listen_cursor = end_t
        return pcm.tobytes(), sr_out, 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._compute()
            except Exception:
                self._err_count += 1
                if self._err_count <= 3 or self._err_count % 50 == 0:
                    log.exception("audio monitor compute failed (%s)", self._err_count)
            time.sleep(0.05)  # ~20 Hz

    def _compute(self) -> None:
        use_ext = bool(
            getattr(self.audio, "_ext_live", False)
            and getattr(self.audio, "_ext_ring", None) is not None
        )
        if use_ext:
            sr = int(
                getattr(getattr(self.audio, "_ext_cfg", None), "sample_rate", 0)
                or self.audio.ac.sample_rate
            )
            n_fft = 1 << int(np.floor(np.log2(max(1024, min(4096, sr // 8)))))
            win_sec = max(0.08, (n_fft * 1.5) / max(1, sr))
            samples, end_t = self.audio._ext_ring.read_last_seconds(win_sec)
        else:
            sr = self.audio.ac.sample_rate
            n_fft = 1 << int(np.floor(np.log2(max(256, min(self.n_fft, sr // 4)))))
            win_sec = max(0.08, (n_fft * 1.5) / max(1, sr))
            samples, end_t = self.audio.ring.read_last_seconds(win_sec)
        now = time.time()
        filled = self.audio.ring.filled_seconds
        astats = self.audio.stats
        live = bool(astats.get("live"))

        # Detect frozen ring (same end time for many frames)
        if end_t and abs(end_t - self._last_ring_t) < 1e-6:
            self._stale_count += 1
        else:
            self._stale_count = 0
            self._last_ring_t = end_t or 0.0
        stale = self._stale_count > 8  # ~0.4s without new audio

        if samples.size == 0 or samples.shape[0] < 64 or (not live and filled < 0.05):
            with self._lock:
                self._latest = {
                    "t": now,
                    "ok": False,
                    "stale": True,
                    "sample_rate": sr,
                    "channels": self.audio.ac.channels,
                    "levels": [],
                    "spectra": [],
                    "waterfalls": [],
                    "mix_rms": 0.0,
                    "mix_db": -120.0,
                    "mix_level": 0.0,
                    "filled_sec": filled,
                    "listen_channel": self._listen_channel,
                    "listen_gain": self._listen_gain,
                    "note": "audio buffer empty — waiting for mic",
                    "backend": astats.get("backend"),
                    "device": astats.get("device"),
                }
            return

        x = samples.astype(np.float64) / 2147483648.0
        n_ch = x.shape[1]
        if len(self._waterfalls) != n_ch:
            self._waterfalls = [
                deque(maxlen=self.waterfall_rows) for _ in range(n_ch)
            ]

        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        # Bird-useful band; go higher at 48 kHz so waterfall shows chirps up high
        # Live UI: full Nyquist (or config), capped for payload size
        cfg_fmax = getattr(self.audio.night, "spec_fmax", None)
        f_max = float(cfg_fmax) if cfg_fmax else (sr / 2.0 - 1)
        f_max = min(max(f_max, 8000.0), sr / 2.0 - 1, 24000.0)
        f_min = 80.0
        mask = (freqs >= f_min) & (freqs <= f_max)
        freqs_out = freqs[mask]

        levels = []
        spectra = []
        waterfalls = []

        mix = x.mean(axis=1)
        mix_rms = float(np.sqrt(np.mean(mix * mix)))
        # Adaptive relative scale so quiet outdoor meters still move
        self._rel_floor = 0.98 * self._rel_floor + 0.02 * max(mix_rms * 0.3, 1e-7)
        self._rel_ceil = 0.97 * self._rel_ceil + 0.03 * max(mix_rms * 4.0, self._rel_floor * 8)
        if self._rel_ceil < self._rel_floor * 4:
            self._rel_ceil = self._rel_floor * 4

        # --- Mix spectrum / waterfall (primary UI path, one FFT) ---
        window = np.hanning(n_fft)
        mix_seg = mix[-n_fft:]
        if len(mix_seg) < n_fft:
            mix_seg = np.pad(mix_seg, (n_fft - len(mix_seg), 0))
        mix_mag = np.abs(np.fft.rfft(mix_seg * window))
        mix_mag = mix_mag[mask]
        mix_db_spec = 20.0 * np.log10(mix_mag + 1e-12)
        p15 = float(np.percentile(mix_db_spec, 15))
        p98 = float(np.percentile(mix_db_spec, 98))
        floor = 0.55 * min(p15 - 3.0, -95.0) + 0.45 * (-95.0)
        ceil = 0.55 * max(p98 + 2.0, floor + 18.0) + 0.45 * (-38.0)
        if ceil <= floor + 10:
            ceil = floor + 25.0
        mix_norm = np.clip((mix_db_spec - floor) / (ceil - floor), 0.0, 1.0)
        nb = self.waterfall_bins
        idx = np.linspace(0, max(0, len(mix_norm) - 1), nb).astype(int) if len(mix_norm) else np.array([], dtype=int)
        if len(mix_norm) > nb:
            mix_row = mix_norm[idx]
            f_ds = freqs_out[idx]
        else:
            mix_row = mix_norm
            f_ds = freqs_out
            nb = len(mix_row)
            idx = np.arange(nb)
        mix_row_list = [round(float(v), 4) for v in mix_row]
        peak_i = int(np.argmax(mix_mag)) if len(mix_mag) else 0
        peak_hz = float(freqs_out[peak_i]) if len(freqs_out) else 0.0

        # Rolling mix waterfall
        if not hasattr(self, "_mix_waterfall") or self._mix_waterfall.maxlen != self.waterfall_rows:
            self._mix_waterfall = deque(maxlen=self.waterfall_rows)
        if not stale and live:
            self._mix_waterfall.append(mix_row_list)

        # Waveform for UI (downsample last ~50ms of mix)
        n_wave = min(len(mix), max(64, int(sr * 0.05)))
        wave = mix[-n_wave:]
        # gain-normalize for visible outdoor waveforms
        w_peak = float(np.max(np.abs(wave))) + 1e-9
        wave_gain = min(80.0, 0.85 / w_peak)
        wave_ds = 256
        if len(wave) > wave_ds:
            widx = np.linspace(0, len(wave) - 1, wave_ds).astype(int)
            wave_out = (wave[widx] * wave_gain).clip(-1, 1)
        else:
            wave_out = (wave * wave_gain).clip(-1, 1)
        waveform = [round(float(v), 4) for v in wave_out]

        for c in range(n_ch):
            ch = x[:, c]
            rms = float(np.sqrt(np.mean(ch * ch)))
            peak = float(np.max(np.abs(ch)))
            levels.append(
                {
                    "ch": c,
                    "rms": rms,
                    "peak": peak,
                    "db": _db(rms),
                    "level": _level_ui(rms),
                    "level_rel": _level_rel(rms, self._rel_floor, self._rel_ceil),
                    "peak_level": _level_ui(peak),
                }
            )
            # Light per-channel spectrum every other frame (cheaper)
            if self._frame_i % 2 == 0:
                seg = ch[-n_fft:]
                if len(seg) < n_fft:
                    seg = np.pad(seg, (n_fft - len(seg), 0))
                mag = np.abs(np.fft.rfft(seg * window))[mask]
                sdb = 20.0 * np.log10(mag + 1e-12)
                norm = np.clip((sdb - floor) / (ceil - floor), 0.0, 1.0)
                if len(norm) > nb:
                    row = norm[idx]
                else:
                    row = norm
                row_list = [round(float(v), 4) for v in row]
            else:
                row_list = mix_row_list
            if not stale and live:
                if len(self._waterfalls) == n_ch:
                    self._waterfalls[c].append(row_list)
            spectra.append(
                {
                    "ch": c,
                    "bins": row_list,
                    "freqs": [round(float(f), 1) for f in f_ds],
                    "f_min": f_min,
                    "f_max": float(f_max),
                    "peak_hz": round(peak_hz, 1),
                }
            )
            waterfalls.append(
                {
                    "ch": c,
                    "rows": list(self._waterfalls[c]) if self._waterfalls else [],
                    "f_min": f_min,
                    "f_max": float(f_max),
                    "n_bins": nb,
                    "peak_hz": round(peak_hz, 1),
                }
            )

        mix_level = _level_ui(mix_rms)
        mix_level_rel = _level_rel(mix_rms, self._rel_floor, self._rel_ceil)
        self._frame_i = getattr(self, "_frame_i", 0) + 1

        payload = {
            "t": now,
            "ring_t": end_t,
            "ok": bool(live and not stale),
            "stale": stale or not live,
            "sample_rate": sr,
            "channels": n_ch,
            "mic": "analog" if use_ext else "kinect",
            "levels": levels,
            "spectra": spectra,
            "waterfalls": waterfalls,
            "mix_spectrum": {
                "bins": mix_row_list,
                "freqs": [round(float(f), 1) for f in f_ds],
                "f_min": f_min,
                "f_max": float(f_max),
            },
            "mix_waterfall": {
                "rows": list(self._mix_waterfall),
                "f_min": f_min,
                "f_max": float(f_max),
                "n_bins": nb,
                "peak_hz": round(peak_hz, 1),
            },
            "waveform": waveform,
            "mix_rms": mix_rms,
            "mix_db": _db(mix_rms),
            "mix_level": mix_level,
            "mix_level_rel": mix_level_rel,
            "peak_hz": round(peak_hz, 1),
            "listen_channel": self._listen_channel,
            "listen_gain": self._listen_gain,
            "filled_sec": filled,
            "backend": astats.get("backend"),
            "device": astats.get("device"),
            "noise_floor": astats.get("noise_floor"),
            "event_threshold": astats.get("event_threshold"),
            "events_night": astats.get("events_night"),
            "note": (
                "stale — mic stream not updating"
                if (stale or not live)
                else None
            ),
        }
        with self._lock:
            self._latest = payload


def _db(rms: float) -> float:
    return float(20.0 * np.log10(max(rms, 1e-12)))


def _level_ui(x: float) -> float:
    """Map absolute amplitude to 0..1 for quiet outdoor Kinect mics."""
    db = _db(x)
    # -90 dB → 0, -25 dB → 1
    return float(np.clip((db + 90.0) / 65.0, 0.0, 1.0))


def _level_rel(x: float, floor: float, ceil: float) -> float:
    """Relative 0..1 against recent noise floor / peaks — snappier outdoor meters."""
    if ceil <= floor:
        return 0.0
    # use log space for quiet signals
    lx = _db(x)
    lf = _db(floor)
    lc = _db(ceil)
    return float(np.clip((lx - lf) / max(1e-6, lc - lf), 0.0, 1.0))
