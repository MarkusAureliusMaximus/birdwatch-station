"""Kinect v2 capture via shared-memory grabber (primary) or JPEG drop-folder."""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from birdwatch.config import Settings
from birdwatch.ring_buffer import RingBuffer
from birdwatch.shm_frames import DepthShmFrame, DepthShmReader, KinectShmReader

log = logging.getLogger(__name__)


class KinectCapture:
    """
    Latest frame + timed JPEG ring for clip export.

    Hot path: POSIX shm RGBX double-buffer from kinect_grabber (~30 fps @ 1080p).
    Ring path: JPEG encode only for event pre-roll (not on the live critical path).
    """

    def __init__(self, settings: Settings) -> None:
        self.cfg = settings
        self.v = settings.buffers.video
        self.ring: RingBuffer[bytes] = RingBuffer(self.v.duration_sec)
        self._latest: np.ndarray | None = None
        self._latest_ir: np.ndarray | None = None
        self._latest_depth: DepthShmFrame | None = None
        self._depth_seq = 0
        self._depth_t = 0.0
        self._latest_t = 0.0
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fps = 0.0
        self._grab_mode = "none"
        self._stream_kind = "color"
        self._jpeg_live: bytes | None = None
        self._jpeg_quality = 78
        self._ring_jpeg_quality = 76  # smaller JPEGs → less RAM in 36s ring
        self._frame_count = 0
        self._t0 = time.time()
        self._prefer_ir = False
        self._last_live_enc = 0.0
        self._ring_encode_budget_ms = 22.0  # skip ring JPEG if encode too slow
        # Async ring JPEG so shm poll stays near 30 fps (cap queue — each is ~6MB BGR)
        self._ring_q: list[tuple[float, np.ndarray]] = []
        self._ring_q_lock = threading.Lock()
        self._ring_thread: threading.Thread | None = None
        # Day/night grabber mode: "color" | "ir" — switching restarts kinect_grabber
        day_mode = getattr(self.v, "stream_mode", "color") or "color"
        if day_mode not in ("color", "ir", "both"):
            day_mode = "color"
        self._day_mode = "color" if day_mode == "both" else day_mode
        self._requested_mode = self._day_mode
        self._active_mode = self._day_mode
        self._mode_lock = threading.Lock()

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def mode(self) -> str:
        return f"{self._grab_mode}:{self._stream_kind}"

    def set_prefer_ir(self, prefer: bool) -> None:
        """Prefer IR frames for vision/live; restarts grabber into IR mode at night."""
        self._prefer_ir = bool(prefer)
        # Night → pure IR stream (512x424 gray). Day → color (or configured day mode).
        want = "ir" if prefer else self._day_mode
        if want not in ("color", "ir"):
            want = "ir" if prefer else "color"
        with self._mode_lock:
            if want != self._requested_mode:
                log.info(
                    "Kinect stream request %s → %s (prefer_ir=%s)",
                    self._requested_mode,
                    want,
                    prefer,
                )
                self._requested_mode = want

    def latest_bgr(self) -> np.ndarray | None:
        with self._lock:
            if self._prefer_ir:
                if self._latest_ir is not None:
                    return self._latest_ir.copy()
                # Fall back to color while IR grabber is starting
                if self._latest is not None:
                    return self._latest.copy()
                return None
            return None if self._latest is None else self._latest.copy()

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg_live

    def latest_depth(self) -> DepthShmFrame | None:
        """Most recent Kinect depth frame (native + optional color-aligned)."""
        with self._lock:
            return self._latest_depth

    @property
    def depth_live(self) -> bool:
        return bool(self._latest_depth and (time.time() - self._depth_t) < 1.5)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._ring_thread = threading.Thread(
            target=self._ring_encode_loop, name="ring-jpeg", daemon=True
        )
        self._ring_thread.start()
        self._thread = threading.Thread(target=self._run, name="kinect-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._ring_thread:
            self._ring_thread.join(timeout=3)

    def window_frames(
        self,
        start_t: float,
        end_t: float,
        *,
        max_frames: int = 96,
        max_side: int = 1280,
    ) -> list[tuple[float, np.ndarray]]:
        """
        Decode ring JPEGs to BGR for export.

        Hard caps prevent multi‑GB spikes:
        - max_frames: 96 @ 1280px ≈ ~0.35GB peak (was 200 @ 1080p ≈ 1.2GB+)
        - max_side: downscale long-edge so 48s visits stay exportable on 8–14GB hosts
        Uniformly subsample when the window is denser than max_frames.
        """
        items = self.ring.window(start_t, end_t)
        if not items:
            return []
        max_frames = max(8, min(int(max_frames), 160))
        max_side = max(480, min(int(max_side), 1920))
        if len(items) > max_frames:
            # Even subsample so pre/post roll still covered
            step = len(items) / float(max_frames)
            items = [items[int(i * step)] for i in range(max_frames)]
        out: list[tuple[float, np.ndarray]] = []
        for i in items:
            arr = np.frombuffer(i.item, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            m = max(h, w)
            if m > max_side:
                scale = max_side / float(m)
                img = cv2.resize(
                    img,
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            out.append((i.t, img))
        return out

    def push_bgr(
        self,
        bgr: np.ndarray,
        t: float | None = None,
        *,
        is_ir: bool = False,
        to_ring: bool = True,
    ) -> None:
        """Push a decoded BGR frame (from shm). Live path always; ring JPEG optional."""
        now = time.time() if t is None else t
        # NOTE: do NOT run heavy outdoor_balance here — it killed capture FPS (~2).
        # Balance is applied in vision/live paths only.
        with self._lock:
            if is_ir:
                if bgr.ndim == 2:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
                self._latest_ir = bgr
            else:
                self._latest = bgr

            use = (is_ir and self._prefer_ir) or (not is_ir and not self._prefer_ir)
            if self._prefer_ir and is_ir:
                use = True
                self._stream_kind = "ir"
            elif not self._prefer_ir and not is_ir:
                use = True
                self._stream_kind = "color"
            elif self._prefer_ir and not is_ir and self._latest_ir is None:
                use = True
                self._stream_kind = "color"
            else:
                use = is_ir == self._prefer_ir

            if not use:
                return

            last = self.ring.latest()
            # Cap ring density: full 30 fps × 36s JPEG ring was multi‑hundred MB+
            # and spikes during encode. Live view still uses latest frame at full rate.
            target = max(1, self.v.target_fps)
            if is_ir or self._prefer_ir:
                target = min(target, 10)
            else:
                target = min(target, 15)  # day pre-roll density (was 30)
            min_dt = 1.0 / target
            store_ring = to_ring and (
                last is None or (now - last.t) >= (min_dt * 0.85)
            )

            self._latest_t = now
            self._frame_count += 1
            elapsed = now - self._t0
            if elapsed >= 1.0:
                self._fps = self._frame_count / elapsed
                self._frame_count = 0
                self._t0 = now

            self._maybe_encode_live(bgr)

        if store_ring:
            # Queue a *copy* for background JPEG (keeps shm loop free)
            with self._ring_q_lock:
                if len(self._ring_q) < 4:
                    self._ring_q.append((now, bgr.copy()))
                # else drop — prefer live FPS over full ring density

    def _ring_encode_loop(self) -> None:
        while not self._stop.is_set():
            item = None
            with self._ring_q_lock:
                if self._ring_q:
                    item = self._ring_q.pop(0)
            if item is None:
                time.sleep(0.002)
                continue
            now, bgr = item
            t0 = time.perf_counter()
            # Downscale before ring JPEG — full 1080p × 24s was multi‑hundred MB
            # and made export decode spikes freeze the dashboard.
            try:
                h, w = bgr.shape[:2]
                max_side = 960
                m = max(h, w)
                if m > max_side:
                    scale = max_side / float(m)
                    bgr = cv2.resize(
                        bgr,
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
            except Exception:
                pass
            ok, enc = cv2.imencode(
                ".jpg",
                bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), self._ring_jpeg_quality],
            )
            del bgr
            ms = (time.perf_counter() - t0) * 1000
            if not ok:
                continue
            if ms > self._ring_encode_budget_ms * 2:
                self._ring_jpeg_quality = max(68, self._ring_jpeg_quality - 2)
            with self._lock:
                self.ring.append(enc.tobytes(), now)

    def push_frame_jpeg(
        self, bgr: np.ndarray, jpeg: bytes, t: float | None = None, *, is_ir: bool = False
    ) -> None:
        """Legacy drop-folder path: JPEG already encoded."""
        now = time.time() if t is None else t
        with self._lock:
            if is_ir:
                if bgr.ndim == 2:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
                self._latest_ir = bgr
            else:
                self._latest = bgr
            if (is_ir and self._prefer_ir) or (not is_ir and not self._prefer_ir):
                self._stream_kind = "ir" if is_ir else "color"
            else:
                return
            last = self.ring.latest()
            min_dt = 1.0 / max(1, self.v.target_fps)
            if last is None or (now - last.t) >= min_dt * 0.85:
                if jpeg:
                    self.ring.append(jpeg, now)
            self._latest_t = now
            self._frame_count += 1
            elapsed = now - self._t0
            if elapsed >= 1.0:
                self._fps = self._frame_count / elapsed
                self._frame_count = 0
                self._t0 = now
            self._maybe_encode_live(bgr)

    def push_frame(self, bgr: np.ndarray, t: float | None = None) -> None:
        self.push_bgr(bgr, t=t, is_ir=False, to_ring=True)

    def _maybe_encode_live(self, bgr: np.ndarray) -> None:
        now = time.time()
        if now - self._last_live_enc < 0.12:
            return
        self._last_live_enc = now
        h, w = bgr.shape[:2]
        max_w = 720
        if w > max_w:
            scale = max_w / w
            small = cv2.resize(
                bgr, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA
            )
        else:
            small = bgr
        ok, buf = cv2.imencode(
            ".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
        )
        if ok:
            self._jpeg_live = buf.tobytes()

    def _run(self) -> None:
        live = self.cfg.root / "data" / "live"
        live.mkdir(parents=True, exist_ok=True)
        if self._run_shm(live):
            return
        log.warning("shm path failed — falling back to JPEG drop-folder")
        if self._try_drop_folder(live):
            return
        log.warning("No Kinect grabber — test pattern")
        self._grab_mode = "test_pattern"
        self._test_pattern_loop()

    def _start_grabber(
        self,
        exe: Path,
        out_dir: Path,
        mode: str,
        pipeline: str,
        env: dict,
        fps: int,
        *,
        shm: int = 1,
        jpeg: int = 0,
        depth: int = 0,
    ) -> subprocess.Popen | None:
        try:
            proc = subprocess.Popen(
                [
                    str(exe),
                    "--out",
                    str(out_dir),
                    "--fps",
                    str(fps),
                    "--quality",
                    "85",
                    "--pipeline",
                    pipeline,
                    "--mode",
                    mode,
                    "--shm",
                    str(shm),
                    "--jpeg",
                    str(jpeg),
                    "--depth",
                    str(int(depth)),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=env,
            )
            log.info(
                "kinect_grabber mode=%s pipeline=%s fps=%s shm=%s jpeg=%s depth=%s DISPLAY=%s",
                mode,
                pipeline,
                fps,
                shm,
                jpeg,
                depth,
                env.get("DISPLAY", ""),
            )
            return proc
        except Exception:
            log.exception("kinect_grabber failed to start")
            return None

    def _run_shm(self, out_dir: Path) -> bool:
        grabber = self.cfg.root / "scripts" / "kinect_grabber"
        bin_path = Path.home() / ".local" / "bin" / "kinect_grabber"
        exe = next((c for c in (grabber, bin_path) if c.exists()), None)
        if not exe:
            return False

        env = dict(os.environ)
        if not env.get("DISPLAY"):
            for sock in ("/tmp/.X11-unix/X0", "/tmp/.X11-unix/X1"):
                if Path(sock).exists():
                    env["DISPLAY"] = ":" + sock.rsplit("X", 1)[-1]
                    break
        # Outer restart loop — recover from USB blips / wedged grabber / day↔night IR
        restarts = 0
        got_any = False
        while not self._stop.is_set() and restarts < 40:
            restarts += 1
            with self._mode_lock:
                mode = self._requested_mode
            if mode not in ("color", "ir"):
                mode = "color"
            self._active_mode = mode
            # OpenGL packet pipeline segfaults on IR-only streams on this stack.
            # Day color: prefer GL (~30fps). Night IR: force CPU pipeline (stable).
            env_pipe = os.environ.get("BIRDWATCH_KINECT_PIPELINE")
            dcfg = getattr(self.cfg.vision, "depth", None)
            depth_ok = bool(getattr(self.v, "enable_depth", False)) and bool(
                getattr(dcfg, "enabled", True) if dcfg is not None else True
            )
            depth_day = bool(getattr(dcfg, "day", False)) if dcfg is not None else False
            # GL + Depth segfaults on this libfreenect2/OpenGL stack (same as IR+GL).
            if mode == "ir":
                pipeline = env_pipe if env_pipe == "cpu" else "cpu"
            elif depth_ok and depth_day:
                pipeline = "cpu"
                log.warning(
                    "Day depth ON — CPU pipeline (~6 fps). "
                    "Set vision.depth.day: false to restore 30 fps GL color."
                )
            else:
                pipeline = env_pipe or ("gl" if env.get("DISPLAY") else "cpu")
            # IR sensor is ~30 Hz; request full rate (CPU path was bottleneck, now optimized)
            grab_fps = 30 if mode == "ir" else max(24, min(int(self.v.target_fps), 30))
            # Brief settle after color↔IR USB mode change
            if restarts > 1:
                time.sleep(0.8)

            want_depth = 1 if (
                mode == "ir"
                or (depth_ok and depth_day)
            ) else 0
            proc = self._start_grabber(
                exe, out_dir, mode, pipeline, env, grab_fps, shm=1, jpeg=0,
                depth=want_depth,
            )
            if not proc:
                time.sleep(1.5)
                continue

            # CRITICAL: never leave KinectShmReader FDs open across retries.
            # A prior bug opened a new mmap each attach attempt without closing,
            # hitting 1024 FDs → "Too many open files" and a hung dashboard.
            reader: KinectShmReader | None = None
            depth_reader: DepthShmReader | None = None
            have_frame = False
            t0 = time.time()
            try:
                while time.time() - t0 < 15.0 and not self._stop.is_set():
                    if Path("/dev/shm/birdwatch_kinect_v2").exists():
                        try:
                            if reader is None:
                                reader = KinectShmReader()
                            # Wait until writer publishes at least one frame
                            for _ in range(40):
                                if reader is not None and reader.poll() is not None:
                                    have_frame = True
                                    got_any = True
                                    break
                                if proc.poll() is not None:
                                    break
                                time.sleep(0.05)
                            if have_frame:
                                break
                            # Soft reset reader for next try (close FD)
                            if reader is not None:
                                reader.close()
                                reader = None
                        except Exception as e:
                            log.debug("shm attach retry: %s", e)
                            if reader is not None:
                                try:
                                    reader.close()
                                except Exception:
                                    pass
                                reader = None
                    if proc.poll() is not None:
                        err = ""
                        try:
                            if proc.stderr:
                                err = proc.stderr.read().decode(
                                    "utf-8", errors="replace"
                                )[-400:]
                        except Exception:
                            pass
                        log.warning(
                            "grabber died before frames (attempt %s): %s %s",
                            restarts,
                            proc.returncode,
                            err,
                        )
                        break
                    time.sleep(0.05)

                if reader is None or not have_frame:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=2)
                        except Exception:
                            proc.kill()
                    log.warning(
                        "shm not producing frames (attempt %s) — retry", restarts
                    )
                    time.sleep(1.0)
                    continue

                self._grab_mode = "shm"
                log.info(
                    "Kinect shared-memory capture active (attempt %s, mode=%s)",
                    restarts,
                    mode,
                )
                idle = 0
                if want_depth:
                    try:
                        if Path("/dev/shm/birdwatch_kinect_depth").exists():
                            depth_reader = DepthShmReader()
                    except Exception:
                        log.debug("depth shm attach deferred", exc_info=True)
                while not self._stop.is_set():
                    # Day↔night IR switch: tear down grabber and relaunch with new mode
                    with self._mode_lock:
                        want = self._requested_mode
                    if want != self._active_mode:
                        log.info(
                            "Restarting grabber for mode switch %s → %s",
                            self._active_mode,
                            want,
                        )
                        restarts = 0  # mode switch is intentional, not a failure storm
                        break
                    if proc.poll() is not None:
                        err = ""
                        try:
                            if proc.stderr:
                                err = proc.stderr.read().decode(
                                    "utf-8", errors="replace"
                                )[-400:]
                        except Exception:
                            pass
                        log.warning(
                            "kinect_grabber exited %s %s — restarting",
                            proc.returncode,
                            err,
                        )
                        break
                    fr = reader.poll()
                    if fr is not None:
                        idle = 0
                        got_any = True
                        is_ir = fr.format == 2 or mode == "ir"
                        bgr = fr.bgr
                        if is_ir and bgr is not None and bgr.ndim == 2:
                            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
                        self.push_bgr(
                            bgr, t=fr.timestamp or time.time(), is_ir=is_ir
                        )
                    if depth_reader is None and want_depth:
                        try:
                            if Path("/dev/shm/birdwatch_kinect_depth").exists():
                                depth_reader = DepthShmReader()
                        except Exception:
                            depth_reader = None
                    if depth_reader is not None:
                        try:
                            dfr = depth_reader.poll()
                        except Exception:
                            dfr = None
                        if dfr is not None:
                            with self._lock:
                                self._latest_depth = dfr
                                self._depth_seq = dfr.frame_seq
                                self._depth_t = time.time()
                    else:
                        idle += 1
                        time.sleep(0.001)
                    if idle > 8000:  # ~8s without a new frame
                        log.warning("shm idle — restarting grabber")
                        break
            finally:
                if depth_reader is not None:
                    try:
                        depth_reader.close()
                    except Exception:
                        pass
                    depth_reader = None
                if reader is not None:
                    try:
                        reader.close()
                    except Exception:
                        pass
                    reader = None
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    # Drain stderr pipe so it cannot leak as an open FD
                    try:
                        if proc.stderr:
                            proc.stderr.close()
                    except Exception:
                        pass
            time.sleep(0.5)

        return got_any or self._latest is not None

    def _try_drop_folder(self, out_dir: Path) -> bool:
        """JPEG fallback with --shm 0 --jpeg 1."""
        out_dir.mkdir(parents=True, exist_ok=True)
        color_path = out_dir / "frame.jpg"
        grabber = self.cfg.root / "scripts" / "kinect_grabber"
        bin_path = Path.home() / ".local" / "bin" / "kinect_grabber"
        exe = next((c for c in (grabber, bin_path) if c.exists()), None)
        env = dict(os.environ)
        if not env.get("DISPLAY"):
            for sock in ("/tmp/.X11-unix/X0", "/tmp/.X11-unix/X1"):
                if Path(sock).exists():
                    env["DISPLAY"] = ":" + sock.rsplit("X", 1)[-1]
                    break
        pipeline = os.environ.get("BIRDWATCH_KINECT_PIPELINE") or (
            "gl" if env.get("DISPLAY") else "cpu"
        )
        mode = "color"
        grab_fps = max(12, min(int(self.v.target_fps), 24))
        proc = None
        if exe:
            proc = self._start_grabber(
                exe, out_dir, mode, pipeline, env, grab_fps, shm=0, jpeg=1
            )
        self._grab_mode = "jpeg_drop"
        last_c = 0.0
        idle = 0
        while not self._stop.is_set():
            got = False
            try:
                if color_path.exists():
                    m = color_path.stat().st_mtime
                    if m != last_c:
                        last_c = m
                        jpeg = color_path.read_bytes()
                        img = cv2.imdecode(
                            np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                        )
                        if img is not None:
                            self.push_frame_jpeg(img, jpeg, is_ir=False)
                            got = True
            except Exception:
                log.exception("drop folder read error")
            if got:
                idle = 0
            else:
                idle += 1
            if proc is not None and proc.poll() is not None:
                return self._latest is not None
            if proc is None and idle > 80:
                return False
            time.sleep(0.01)
        if proc and proc.poll() is None:
            proc.terminate()
        return self._latest is not None

    def _test_pattern_loop(self) -> None:
        w, h = 960, 540
        i = 0
        period = 1.0 / max(1, min(self.v.target_fps, 20))
        while not self._stop.is_set():
            t = time.time()
            img = np.zeros((h, w, 3), dtype=np.uint8)
            img[:] = (25, 35, 28)
            x = int((np.sin(i / 20) * 0.4 + 0.5) * w)
            y = int((np.cos(i / 17) * 0.3 + 0.5) * h)
            cv2.circle(img, (x, y), 16, (40, 200, 255), -1, cv2.LINE_AA)
            self.push_frame(img, t)
            i += 1
            sleep = period - (time.time() - t)
            if sleep > 0:
                time.sleep(sleep)
