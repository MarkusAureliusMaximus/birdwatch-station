#!/usr/bin/env python3
"""
Birdwatch external health watchdog (robust, low false-positive).

Why: process stays *active* while camera/audio/HTTP freeze or RAM thrash.
systemd Restart=on-failure never fires for that.

Policy (v2):
  - HARD fails (restart after 1–2 consecutive checks): service down, no HTTP,
    audio dead, camera stalled, grabber missing
  - SOFT fails (need 2 consecutive ticks ~6 min): high memory alone,
    night-but-color (often a light-probe flash)
  - Skip night-stream check during light probe / dusk-dawn hour edges
  - Cooldown + hourly restart budget

Install:
  cp scripts/birdwatch-watchdog.{service,timer} ~/.config/systemd/user/
  systemctl --user daemon-reload && systemctl --user enable --now birdwatch-watchdog.timer
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(os.environ.get("BIRDWATCH_ROOT", Path.home() / "birdwatch")).expanduser()
STATUS_URL = os.environ.get(
    "BIRDWATCH_STATUS_URL", "http://127.0.0.1:8787/api/status?lite=1"
)
LOG_PATH = ROOT / "logs" / "watchdog.log"
STATE_PATH = ROOT / "data" / "watchdog_state.json"

HTTP_TIMEOUT_SEC = 5.0
HTTP_RETRIES = 2
MIN_VIDEO_FPS = 0.8
MIN_BUFFER_FRAMES = 8
# Restart only if memory stays high across ticks (export spikes are brief).
# 14GB host: ~6–7GB thrash freezes :8787 for phones/laptops — restart earlier.
MAX_RSS_MB_HARD = 5000.0  # immediate restart — thrash freezes Wi‑Fi dashboard
MAX_RSS_MB_SOFT = 3800.0  # need consecutive ticks (~6 min)
STARTUP_GRACE_SEC = 120.0
# Memory thrash freezes remote browsers — recover faster than old 10–15 min
RESTART_COOLDOWN_SEC = 4 * 60
MAX_RESTARTS_PER_HOUR = 8
# Soft issues need this many consecutive unhealthy ticks
SOFT_STREAK_NEED = 2


def log(msg: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def load_state() -> dict:
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "restarts": [],
        "last_ok": None,
        "last_fail": None,
        "soft_streak": 0,
        "hard_streak": 0,
        "last_soft_reasons": [],
        "last_hard_reasons": [],
    }


def save_state(st: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def fetch_status() -> dict | None:
    last_err: Exception | None = None
    for attempt in range(HTTP_RETRIES):
        try:
            req = urllib.request.Request(
                STATUS_URL, headers={"Accept": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            last_err = e
            if attempt + 1 < HTTP_RETRIES:
                time.sleep(1.2)
    log(f"HTTP status failed after {HTTP_RETRIES} tries: {last_err}")
    return None


def service_active() -> bool:
    try:
        r = subprocess.run(
            ["systemctl", "--user", "is-active", "birdwatch.service"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return r.stdout.strip() == "active"
    except Exception:
        return False


def service_active_enter_unix() -> float | None:
    try:
        r = subprocess.run(
            [
                "systemctl",
                "--user",
                "show",
                "birdwatch.service",
                "-p",
                "ActiveEnterTimestampMonotonic",
                "--value",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        mono_us = int((r.stdout or "0").strip() or "0")
        if mono_us <= 0:
            return None
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        boot = time.time() - uptime
        return boot + mono_us / 1_000_000.0
    except Exception:
        return None


def pgrep(pattern: str) -> bool:
    try:
        r = subprocess.run(
            ["pgrep", "-f", pattern],
            capture_output=True,
            timeout=5,
        )
        return r.returncode == 0
    except Exception:
        return False


def near_schedule_edge(hour: int, minute: int) -> bool:
    """Dusk/dawn walls cause brief color↔IR flips — don't restart for those."""
    # Soft night starts ~20:00, force IR 21:00, day 06:00, force day 10:00
    edges = {(19, 55), (20, 0), (20, 5), (20, 55), (21, 0), (21, 5), (5, 55), (6, 0), (6, 5)}
    for eh, em in edges:
        if hour == eh and abs(minute - em) <= 8:
            return True
        # also catch hour rollover neighborhoods
    if hour in (20, 21, 5, 6) and minute <= 10:
        return True
    if hour in (19, 20, 5) and minute >= 50:
        return True
    return False


def _norm_reason(r: str) -> str:
    """Strip changing numbers so soft streaks accumulate (was stuck at 1 forever)."""
    import re

    if r.startswith("memory_rss"):
        return "memory_high"
    if r.startswith("camera_stalled"):
        return "camera_stalled"
    if r.startswith("night_but_stream"):
        return "night_but_stream"
    return re.sub(r"\d+(\.\d+)?", "N", r)


def diagnose(st: dict | None) -> tuple[list[str], list[str]]:
    """
    Returns (hard_reasons, soft_reasons).
    Hard → restart sooner; soft → need streak.
    """
    hard: list[str] = []
    soft: list[str] = []

    if not service_active():
        hard.append("service_not_active")
        return hard, soft
    if st is None:
        hard.append("http_timeout_or_error")
        return hard, soft

    audio = st.get("audio") or {}
    video = st.get("video") or {}
    memory = st.get("memory") or {}
    light = st.get("light") or {}
    night = bool(st.get("night"))
    stream = str(st.get("vision_stream") or video.get("mode") or "")

    if not audio.get("live"):
        hard.append("audio_not_live")

    fps = float(video.get("fps") or 0)
    frames = int(video.get("buffer_frames") or 0)
    if fps < MIN_VIDEO_FPS and frames < MIN_BUFFER_FRAMES:
        hard.append("camera_stalled")

    mode = str(video.get("mode") or "")
    if mode.startswith("shm") and not pgrep("kinect_grabber"):
        hard.append("kinect_grabber_missing")

    rss = float(memory.get("rss_mb") or 0)
    # Stable labels only (never embed RSS in reason strings — that broke soft streaks)
    if rss >= MAX_RSS_MB_HARD or (memory.get("pressure") and rss >= 5200):
        hard.append("memory_high")
    elif rss >= MAX_RSS_MB_SOFT or (memory.get("pressure") and rss >= 4000):
        soft.append("memory_high")

    # Night should be IR — but NOT during light probe or schedule edges
    probing = bool(light.get("probing"))
    now = datetime.now()
    if (
        night
        and not probing
        and "ir" not in stream.lower()
        and not near_schedule_edge(now.hour, now.minute)
    ):
        soft.append("night_but_stream")

    return hard, soft


def can_restart(state: dict) -> tuple[bool, str]:
    now = time.time()
    restarts: list[float] = [t for t in (state.get("restarts") or []) if now - t < 3600]
    state["restarts"] = restarts
    if restarts and (now - restarts[-1]) < RESTART_COOLDOWN_SEC:
        left = int(RESTART_COOLDOWN_SEC - (now - restarts[-1]))
        return False, f"cooldown ({left}s left)"
    if len(restarts) >= MAX_RESTARTS_PER_HOUR:
        return False, f"max {MAX_RESTARTS_PER_HOUR} restarts/hour"
    return True, "ok"


def restart_station() -> bool:
    log("RESTART: stopping birdwatch (SIGKILL if needed)")
    try:
        subprocess.run(
            ["systemctl", "--user", "kill", "-s", "SIGKILL", "birdwatch.service"],
            timeout=15,
            check=False,
        )
    except Exception as e:
        log(f"kill warn: {e}")
    subprocess.run(["pkill", "-9", "-f", "kinect_grabber"], check=False)
    subprocess.run(["pkill", "-9", "-f", "arecord -D plughw:1"], check=False)
    time.sleep(2)
    try:
        Path("/dev/shm/birdwatch_kinect_v2").unlink(missing_ok=True)
    except Exception:
        pass
    subprocess.run(
        ["systemctl", "--user", "reset-failed", "birdwatch.service"],
        check=False,
        timeout=10,
    )
    r = subprocess.run(
        ["systemctl", "--user", "start", "birdwatch.service"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r.returncode != 0:
        log(f"start failed: {r.stderr or r.stdout}")
        return False
    for i in range(45):
        if fetch_status() is not None:
            log(f"RESTART: HTTP up after {i + 1}s")
            return True
        time.sleep(1)
    log("RESTART: service started but HTTP still down after 45s")
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Birdwatch health watchdog v2")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-restart", action="store_true")
    args = ap.parse_args()

    state = load_state()
    now = time.time()

    if args.force_restart:
        if args.dry_run:
            log("dry-run: would force restart")
            return 0
        ok, reason = can_restart(state)
        if not ok:
            log(f"force restart blocked: {reason}")
            return 2
        if restart_station():
            state.setdefault("restarts", []).append(now)
            state["soft_streak"] = 0
            state["hard_streak"] = 0
            save_state(state)
            return 0
        return 1

    started = service_active_enter_unix()
    if started and (now - started) < STARTUP_GRACE_SEC:
        log(f"ok: startup grace ({int(STARTUP_GRACE_SEC - (now - started))}s left)")
        state["last_ok"] = now
        state["soft_streak"] = 0
        state["hard_streak"] = 0
        save_state(state)
        return 0

    st = fetch_status()
    hard, soft = diagnose(st)

    if not hard and not soft:
        state["last_ok"] = now
        state["last_fail"] = None
        state["soft_streak"] = 0
        state["hard_streak"] = 0
        state["last_soft_reasons"] = []
        state["last_hard_reasons"] = []
        save_state(state)
        if st:
            v = st.get("video") or {}
            a = st.get("audio") or {}
            m = st.get("memory") or {}
            log(
                f"ok night={st.get('night')} stream={st.get('vision_stream')} "
                f"fps={v.get('fps')} audio_live={a.get('live')} "
                f"rss={m.get('rss_mb')}MB viewers={st.get('viewers')}"
            )
        else:
            log("ok")
        return 0

    # Update streaks using normalized reason keys (ignore changing RSS numbers)
    hard_n = {_norm_reason(r) for r in hard}
    soft_n = {_norm_reason(r) for r in soft}

    if hard_n:
        prev = set(state.get("last_hard_reasons") or [])
        if prev and prev.isdisjoint(hard_n):
            state["hard_streak"] = 1
        else:
            state["hard_streak"] = int(state.get("hard_streak") or 0) + 1
        state["last_hard_reasons"] = sorted(hard_n)
    else:
        state["hard_streak"] = 0
        state["last_hard_reasons"] = []

    if soft_n:
        prev_s = set(state.get("last_soft_reasons") or [])
        if prev_s and prev_s.isdisjoint(soft_n):
            state["soft_streak"] = 1
        else:
            state["soft_streak"] = int(state.get("soft_streak") or 0) + 1
        state["last_soft_reasons"] = sorted(soft_n)
    else:
        state["soft_streak"] = 0
        state["last_soft_reasons"] = []

    hard_streak = int(state.get("hard_streak") or 0)
    soft_streak = int(state.get("soft_streak") or 0)

    # HTTP: allow 2 ticks (~6 min) in case of brief export freeze
    hard_need = 2 if hard == ["http_timeout_or_error"] else 1
    # audio/camera: 1 is enough if service is up but dead
    if any(x.startswith("camera_") or x == "audio_not_live" for x in hard):
        hard_need = max(hard_need, 1)

    need_restart = False
    why: list[str] = []
    if hard and hard_streak >= hard_need:
        need_restart = True
        why.extend(hard)
    if soft and soft_streak >= SOFT_STREAK_NEED:
        need_restart = True
        why.extend(soft)

    log(
        f"UNHEALTHY hard={hard} soft={soft} "
        f"hard_streak={hard_streak}/{hard_need} soft_streak={soft_streak}/{SOFT_STREAK_NEED}"
    )
    state["last_fail"] = {
        "t": now,
        "hard": hard,
        "soft": soft,
        "hard_streak": hard_streak,
        "soft_streak": soft_streak,
    }
    save_state(state)

    if not need_restart:
        log("watching (streak not met — no restart yet)")
        return 1

    if args.dry_run:
        log(f"dry-run: would restart for {why}")
        return 1

    ok, reason = can_restart(state)
    if not ok:
        log(f"restart deferred: {reason}")
        return 1

    if restart_station():
        state.setdefault("restarts", []).append(time.time())
        state["soft_streak"] = 0
        state["hard_streak"] = 0
        save_state(state)
        log(f"restart completed for {why}")
        return 0
    log("restart failed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
