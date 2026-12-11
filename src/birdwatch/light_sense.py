"""Ambient light sensing for auto IR ↔ RGB day/night transitions."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class LightSenseConfig:
    enabled: bool = True
    # Mean gray 0–255 on a small downscaled frame
    day_brightness: float = 40.0   # sustained above → RGB day
    night_brightness: float = 18.0  # sustained below → IR night
    hold_sec: float = 40.0
    # While on IR, briefly switch to color to sample real ambient light
    probe_interval_sec: float = 1200.0  # ~20 min RGB sample while on IR (dawn/dusk)
    probe_duration_sec: float = 2.5
    # Safety clamps by wall clock (local hour)
    force_day_start: int = 10
    force_day_end: int = 16
    force_night_start: int = 21  # earlier force IR (was 22)
    force_night_end: int = 5
    ema_alpha: float = 0.12
    # Ignore brightness older than this (stale day value must not force RGB at dusk)
    max_brightness_age_sec: float = 180.0


class LightScheduler:
    """
    Combines wall-clock night window with measured scene brightness.

    Why probe? IR mean brightness is not ambient visible light. At dawn we
    briefly open the RGB stream, sample luminance, then decide.

    Critical: never use a stale daytime brightness reading to force RGB after
    sunset — that bug kept the station on color all night.
    """

    def __init__(self, cfg: LightSenseConfig | None = None) -> None:
        self.cfg = cfg or LightSenseConfig()
        self.brightness: float | None = None
        self._brightness_t: float = 0.0
        self._above_since: float | None = None
        self._below_since: float | None = None
        self._last_probe_t = 0.0
        self._probe_until = 0.0
        self.probing = False
        self._samples_in_probe = 0

    def force_clock(self, hour: int) -> bool | None:
        """Return True/False to force night/day, or None to allow sensing."""
        c = self.cfg
        if c.force_day_start <= hour < c.force_day_end:
            return False  # force day
        # force night band (e.g. 21–05)
        if c.force_night_start <= c.force_night_end:
            if c.force_night_start <= hour < c.force_night_end:
                return True
        else:
            if hour >= c.force_night_start or hour < c.force_night_end:
                return True
        return None

    def measure(self, bgr: np.ndarray, *, is_ir: bool) -> float | None:
        """Update EMA brightness from a color frame. Ignore pure IR samples."""
        if is_ir or bgr is None or bgr.size == 0:
            return self.brightness
        small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            gray = small
        mean = float(np.mean(gray))
        if mean < 0.5:
            return self.brightness
        a = float(self.cfg.ema_alpha)
        if self.brightness is None:
            self.brightness = mean
        else:
            self.brightness = (1.0 - a) * self.brightness + a * mean
        self._brightness_t = time.time()
        return self.brightness

    def brightness_is_fresh(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        if self.brightness is None or self._brightness_t <= 0:
            return False
        return (now - self._brightness_t) <= float(self.cfg.max_brightness_age_sec)

    def reset_brightness(self, reason: str = "") -> None:
        """Clear stale reading (e.g. boot into night with daytime leftover)."""
        self.brightness = None
        self._brightness_t = 0.0
        self._above_since = None
        self._below_since = None
        if reason:
            log.info("Light brightness reset (%s)", reason)

    def decide(
        self,
        *,
        clock_night: bool,
        hour: int,
        currently_night: bool,
        now: float | None = None,
    ) -> bool:
        """Return desired night mode (True = IR / night policy)."""
        now = time.time() if now is None else now
        if not self.cfg.enabled:
            return clock_night

        forced = self.force_clock(hour)
        if forced is not None:
            self._above_since = None
            self._below_since = None
            return forced

        # Stale brightness (common after day→evening) must not force day
        if not self.brightness_is_fresh(now):
            return clock_night

        b = self.brightness
        if b is None:
            return clock_night

        day_thr = self.cfg.day_brightness
        night_thr = self.cfg.night_brightness
        hold = self.cfg.hold_sec

        if b >= day_thr:
            if self._above_since is None:
                self._above_since = now
            self._below_since = None
            need = hold * 0.45 if b >= day_thr * 1.4 else hold
            # Mid-night clock window: porch lights / AGC must not force RGB day.
            # Only allow brightness→day near dawn (force_night_end … force_day_start)
            # or when wall clock is already day.
            dawn_ok = (
                hour >= self.cfg.force_night_end
                and hour < self.cfg.force_day_start
            )
            if now - self._above_since >= need:
                if clock_night and not dawn_ok:
                    return True  # stay night despite bright RGB sample
                return False  # day
        elif b <= night_thr:
            if self._below_since is None:
                self._below_since = now
            self._above_since = None
            need = hold * 0.55 if b <= night_thr * 0.7 else hold
            if now - self._below_since >= need:
                return True  # night
        else:
            self._above_since = None
            self._below_since = None

        # Ambiguous: prefer clock at dusk/dawn edges
        if clock_night and currently_night:
            return True
        return currently_night

    def should_probe(self, *, is_ir: bool, hour: int, now: float | None = None) -> bool:
        """While on IR outside forced-night, sample RGB periodically for dawn."""
        if not self.cfg.enabled or not is_ir:
            return False
        now = time.time() if now is None else now
        if self.force_clock(hour) is True:
            return False  # deep night — stay IR, no RGB probe
        # Only probe near dawn window (clock night ending) to avoid thrashing
        # e.g. force_night_end=5, probe 4–10 only
        if hour >= 12 and hour < self.cfg.force_night_start:
            # evening IR from light sensing — allow rare probes
            pass
        elif hour >= self.cfg.force_night_end and hour < self.cfg.force_day_start:
            pass  # morning dawn probe window
        else:
            # mid-day shouldn't be on IR; if we are, still don't spam probes
            if hour >= self.cfg.force_day_start and hour < self.cfg.force_day_end:
                return False
        if self.probing:
            return False
        return (now - self._last_probe_t) >= self.cfg.probe_interval_sec

    def begin_probe(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.probing = True
        self._probe_until = now + self.cfg.probe_duration_sec
        self._last_probe_t = now
        self._samples_in_probe = 0
        log.info(
            "Light probe → RGB for %.1fs (brightness was %s)",
            self.cfg.probe_duration_sec,
            f"{self.brightness:.1f}" if self.brightness is not None else "n/a",
        )

    def probe_tick(self, now: float | None = None) -> bool:
        """Return True while probe still active."""
        now = time.time() if now is None else now
        if not self.probing:
            return False
        if now >= self._probe_until:
            self.probing = False
            log.info(
                "Light probe done: brightness=%.1f samples=%s",
                self.brightness if self.brightness is not None else -1.0,
                self._samples_in_probe,
            )
            return False
        return True

    def note_probe_sample(self) -> None:
        self._samples_in_probe += 1

    def note_entered_night(self, now: float | None = None) -> None:
        """Reset probe timer so we don't flip IR→RGB the moment night starts."""
        now = time.time() if now is None else now
        self._last_probe_t = now
        self.probing = False
        self._probe_until = 0.0

    def status_dict(self) -> dict:
        age = None
        if self._brightness_t > 0:
            age = round(time.time() - self._brightness_t, 1)
        return {
            "enabled": self.cfg.enabled,
            "brightness": None if self.brightness is None else round(self.brightness, 1),
            "brightness_age_sec": age,
            "day_threshold": self.cfg.day_brightness,
            "night_threshold": self.cfg.night_brightness,
            "probing": self.probing,
            "hold_sec": self.cfg.hold_sec,
        }
