"""UVC close-up camera (Logitech C9xx) — MJPEG, sip-plane focus, bird crops."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from birdwatch.config import Settings
from birdwatch.ring_buffer import RingBuffer
from birdwatch.vision import Detection

log = logging.getLogger(__name__)

_BY_ID = Path("/dev/v4l/by-id")
_SERIAL_HINTS = ("046d_1080p_pro_stream", "046d_c922", "046d_c920", "046d_c930")
_FOCUS_MIN, _FOCUS_MAX, _FOCUS_STEP = 0, 250, 5


def find_closeup_device(device: str = "auto", match: str = "") -> str | None:
    """
    Resolve a stable V4L path for the Logitech close-up cam.

    Prefers /dev/v4l/by-id (survives videoN reshuffles) over /dev/video0.
    """
    if device and device not in ("auto", ""):
        p = Path(device)
        if p.exists():
            return str(p)
        log.warning("Close-up device %s missing — falling back to auto", device)

    candidates: list[Path] = []
    if _BY_ID.is_dir():
        candidates = sorted(
            p for p in _BY_ID.iterdir() if "video-index0" in p.name
        )

    pat = re.compile(match, re.I) if match else None
    scored: list[tuple[int, Path]] = []
    for link in candidates:
        name = link.name
        low = name.lower()
        score = 0
        if pat and (pat.search(name) or pat.search(name.replace("_", " "))):
            score += 100
        if any(h in low for h in _SERIAL_HINTS):
            score += 80
        if "046d" in low and "webcam" in low:
            score += 40
        if "logitech" in low or "046d" in low:
            score += 10
        if score:
            scored.append((score, link))
    if scored:
        scored.sort(key=lambda x: -x[0])
        return str(scored[0][1])

    for n in range(0, 8, 2):
        p = Path(f"/dev/video{n}")
        if p.exists():
            return str(p)
    return None


def _fourcc_int(code: str) -> int:
    code = (code or "MJPG").ljust(4)[:4]
    return cv2.VideoWriter_fourcc(*code)


def _fourcc_str(val: int) -> str:
    return "".join(chr((int(val) >> (8 * i)) & 0xFF) for i in range(4))


def _clamp_roi(box: list[float] | None) -> tuple[float, float, float, float]:
    if not box or len(box) < 4:
        return (0.0, 0.0, 0.50, 0.60)
    x, y, w, h = [float(v) for v in box[:4]]
    x = min(max(x, 0.0), 0.95)
    y = min(max(y, 0.0), 0.95)
    w = min(max(w, 0.08), 1.0 - x)
    h = min(max(h, 0.08), 1.0 - y)
    return (x, y, w, h)


def roi_pixels(
    shape: tuple[int, ...], box: list[float] | None
) -> tuple[int, int, int, int]:
    h, w = int(shape[0]), int(shape[1])
    x, y, bw, bh = _clamp_roi(box)
    x1 = int(x * w)
    y1 = int(y * h)
    x2 = int(min(w, (x + bw) * w))
    y2 = int(min(h, (y + bh) * h))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return 0, 0, w, h
    return x1, y1, x2, y2


def sharpness_of(bgr: np.ndarray, box: list[float] | None = None) -> float:
    if bgr is None or getattr(bgr, "size", 0) == 0:
        return 0.0
    img = bgr
    if box is not None:
        x1, y1, x2, y2 = roi_pixels(bgr.shape, box)
        img = bgr[y1:y2, x1:x2]
        if img.size == 0:
            img = bgr
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    # Downscale a bit so wood grain doesn't dominate a tiny in-focus subject
    gh, gw = gray.shape[:2]
    if max(gh, gw) > 480:
        sc = 480.0 / float(max(gh, gw))
        gray = cv2.resize(
            gray,
            (max(1, int(gw * sc)), max(1, int(gh * sc))),
            interpolation=cv2.INTER_AREA,
        )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _v4l2_set(dev: str, **ctrls: int) -> bool:
    if not ctrls:
        return False
    arg = ",".join(f"{k}={int(v)}" for k, v in ctrls.items())
    try:
        r = subprocess.run(
            ["v4l2-ctl", "-d", dev, "--set-ctrl", arg],
            check=False,
            capture_output=True,
            timeout=3,
        )
        return r.returncode == 0
    except Exception:
        log.debug("v4l2-ctl set failed %s", arg, exc_info=True)
        return False


def _v4l2_get(dev: str, name: str) -> int | None:
    try:
        r = subprocess.run(
            ["v4l2-ctl", "-d", dev, "--get-ctrl", name],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        if r.returncode != 0:
            return None
        line = (r.stdout or "").strip()
        if ":" in line:
            return int(line.split(":")[-1].strip())
    except Exception:
        log.debug("v4l2-ctl get %s failed", name, exc_info=True)
    return None


class UvcCapture:
    """
    Latest frame + JPEG ring for a UVC webcam.

    Hardware AF stays off: we lock focus on the sip ROI so a hummingbird at
    the ports is sharp. YOLO / hunt run on a sibling thread in Station.
    """

    def __init__(self, settings: Settings) -> None:
        self.cfg = settings
        self.c = settings.vision.closeup
        self.ring: RingBuffer[bytes] = RingBuffer(float(self.c.ring_sec or 16.0))
        self._latest: np.ndarray | None = None
        self._latest_t = 0.0
        self._jpeg_live: bytes | None = None
        self._jpeg_full: bytes | None = None
        self._portrait_jpeg: bytes | None = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._focus_thread: threading.Thread | None = None
        self._fps = 0.0
        self._live = False
        self._device: str | None = None
        self._size = (int(self.c.width), int(self.c.height))
        self._fourcc = "----"
        self._error: str | None = None
        self._frame_count = 0
        self._hot = False
        self._dets: list[Detection] = []
        self._focus_value: int | None = self.c.focus_value
        self._focus_sharp: float = 0.0
        self._focus_state: str = "idle"
        self._calibrate_evt = threading.Event()
        self._portraits: list[tuple[float, np.ndarray]] = []
        self._visit: list[tuple[float, bytes]] = []
        self._visit_lock = threading.Lock()
        self._visit_until: float = 0.0
        self._tune_path = settings.root / "data" / "live" / "closeup_tune.json"
        self._load_tune()

    def _load_tune(self) -> None:
        try:
            if not self._tune_path.is_file():
                return
            data = json.loads(self._tune_path.read_text(encoding="utf-8"))
            if data.get("rotate") is not None:
                self.c.rotate = float(data["rotate"])
            if data.get("focus") is not None:
                self._focus_value = int(data["focus"])
                self.c.focus_value = self._focus_value
            log.info(
                "Close-up tune loaded rotate=%.1f focus=%s",
                float(self.c.rotate or 0),
                self._focus_value,
            )
        except Exception:
            log.debug("closeup tune load failed", exc_info=True)

    def _save_tune(self) -> None:
        try:
            self._tune_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "rotate": float(self.c.rotate or 0),
                "focus": self._focus_value,
                "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self._tune_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            log.debug("closeup tune save failed", exc_info=True)

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def live(self) -> bool:
        return self._live and (time.time() - self._latest_t) < 2.5

    @property
    def device(self) -> str | None:
        return self._device

    def status_dict(self) -> dict:
        bird = None
        with self._lock:
            birds = [d for d in self._dets if d.label == "bird"]
            if birds:
                b = max(birds, key=lambda d: d.conf)
                bird = {
                    "conf": round(float(b.conf), 3),
                    "box": [round(b.x1), round(b.y1), round(b.x2), round(b.y2)],
                }
        return {
            "enabled": True,
            "live": self.live,
            "fps": round(self._fps, 2),
            "device": self._device,
            "size": list(self._size),
            "fourcc": self._fourcc,
            "rotate": round(float(self.c.rotate or 0), 1),
            "buffer_sec": round(self.ring.duration_filled(), 2),
            "buffer_frames": len(self.ring),
            "error": self._error,
            "focus": self._focus_value,
            "focus_sharp": round(self._focus_sharp, 1),
            "focus_state": self._focus_state,
            "autofocus": bool(self.c.autofocus),
            "hot": self._hot,
            "bird": bird,
            "roi": list(_clamp_roi(list(self.c.focus_roi or []))),
        }

    def latest_bgr(self) -> np.ndarray | None:
        with self._lock:
            return None if self._latest is None else self._latest.copy()

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg_live

    def latest_jpeg_full(self) -> bytes | None:
        with self._lock:
            return self._jpeg_full or self._jpeg_live

    def latest_portrait_jpeg(self) -> bytes | None:
        with self._lock:
            return self._portrait_jpeg

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="closeup-uvc", daemon=True
        )
        self._thread.start()
        self._focus_thread = threading.Thread(
            target=self._focus_loop, name="closeup-focus", daemon=True
        )
        self._focus_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._calibrate_evt.set()
        if self._thread:
            self._thread.join(timeout=4)
        if self._focus_thread:
            self._focus_thread.join(timeout=3)
        self._live = False

    def set_hot(self, hot: bool) -> None:
        """Mark a visit so we keep JPEG frames until export (ring alone is too short)."""
        now = time.time()
        hot = bool(hot)
        if hot and not self._hot:
            pre = self.ring.window(now - 4.0, now)
            with self._visit_lock:
                self._visit = [(i.t, i.item) for i in pre]
            self._visit_until = 0.0
        elif not hot and self._hot:
            # Keep rolling a few seconds of post-roll; export often runs later.
            self._visit_until = now + 8.0
        self._hot = hot

    def _keep_visit_frame(self, blob: bytes, now: float) -> None:
        if not blob:
            return
        holding = self._hot or (self._visit_until > 0 and now < self._visit_until)
        if not holding:
            return
        with self._visit_lock:
            self._visit.append((now, blob))
            cutoff = now - 40.0
            while self._visit and self._visit[0][0] < cutoff:
                self._visit.pop(0)

    def take_visit_jpegs(
        self, start_t: float, end_t: float
    ) -> list[tuple[float, bytes]]:
        """Frames kept for this visit. Does not consume — a second sip may share the buffer."""
        with self._visit_lock:
            items = [
                (t, b) for t, b in self._visit if start_t - 0.4 <= t <= end_t + 0.4
            ]
            if not items and self._visit:
                items = list(self._visit)
            return items

    def set_rotate(self, deg: float) -> float:
        deg = float(deg) % 360.0
        self.c.rotate = deg
        self._save_tune()
        log.info("Close-up rotate set to %.1f", deg)
        return deg

    def set_dets(self, dets: list[Detection]) -> None:
        with self._lock:
            self._dets = list(dets)

    def push_portrait(self, crop: np.ndarray, t: float | None = None) -> None:
        if crop is None or getattr(crop, "size", 0) == 0:
            return
        now = time.time() if t is None else t
        with self._lock:
            self._portraits.append((now, crop))
            if len(self._portraits) > 10:
                self._portraits = self._portraits[-10:]
        try:
            side = int(self.c.portrait_side or 960)
            vis = crop
            h, w = vis.shape[:2]
            m = max(h, w)
            if m > side:
                sc = side / float(m)
                vis = cv2.resize(
                    vis,
                    (max(1, int(w * sc)), max(1, int(h * sc))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, buf = cv2.imencode(
                ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
            )
            if ok:
                with self._lock:
                    self._portrait_jpeg = buf.tobytes()
        except Exception:
            log.debug("closeup portrait jpeg failed", exc_info=True)

    def take_portraits(self) -> list[np.ndarray]:
        with self._lock:
            out = [im for _t, im in self._portraits]
            self._portraits = []
            return out

    def request_calibrate(self) -> None:
        self._focus_state = "queued"
        self._calibrate_evt.set()

    def set_focus(self, value: int, *, persist: bool = True) -> int | None:
        if not self._device:
            return None
        value = int(max(_FOCUS_MIN, min(_FOCUS_MAX, value)))
        value -= value % _FOCUS_STEP
        ok = _v4l2_set(
            self._device,
            focus_automatic_continuous=0,
            focus_absolute=value,
        )
        if not ok:
            log.warning("Close-up focus set %s failed", value)
            return None
        self._focus_value = value
        self.c.autofocus = False
        if persist:
            self._save_tune()
        return value

    def window_jpegs(
        self, start_t: float, end_t: float, *, max_frames: int = 8
    ) -> list[tuple[float, bytes]]:
        visit = self.take_visit_jpegs(start_t, end_t)
        if visit:
            items_t = visit
            max_frames = max(1, min(int(max_frames), 12))
            if len(items_t) > max_frames:
                step = len(items_t) / float(max_frames)
                items_t = [items_t[int(i * step)] for i in range(max_frames)]
            return items_t
        items = self.ring.window(start_t, end_t)
        if not items:
            jpg = self.latest_jpeg_full()
            if jpg:
                return [(self._latest_t or time.time(), jpg)]
            return []
        max_frames = max(1, min(int(max_frames), 12))
        if len(items) > max_frames:
            step = len(items) / float(max_frames)
            items = [items[int(i * step)] for i in range(max_frames)]
        return [(i.t, i.item) for i in items]

    def window_jpegs_dense(
        self,
        start_t: float,
        end_t: float,
        *,
        target_fps: float = 15.0,
        max_frames: int = 240,
    ) -> list[tuple[float, bytes]]:
        """Ordered ring JPEGs, subsampled to target_fps for video export."""
        visit = self.take_visit_jpegs(start_t, end_t)
        if visit:
            items = visit
        else:
            ring_items = self.ring.window(start_t, end_t)
            items = [(i.t, i.item) for i in ring_items]
        if not items:
            return []
        max_frames = max(8, min(int(max_frames), 360))
        if len(items) >= 2:
            span = max(0.05, items[-1][0] - items[0][0])
            want = int(max(8, min(max_frames, span * max(5.0, float(target_fps)))))
            if len(items) > want:
                step = len(items) / float(want)
                items = [items[int(i * step)] for i in range(want)]
        elif len(items) > max_frames:
            items = items[:max_frames]
        return items

    def save_visit_stills(
        self,
        still_dir: Path,
        *,
        stem: str,
        start_t: float,
        end_t: float,
        count: int = 3,
        quality: int = 95,
        root: Path | None = None,
        portraits: list[np.ndarray] | None = None,
    ) -> list[str]:
        """Write the sharpest close-up JPEGs (ROI-scored) plus bird crops."""
        still_dir.mkdir(parents=True, exist_ok=True)
        root = root or self.cfg.root
        roi = list(self.c.focus_roi or [])
        pairs = self.window_jpegs(start_t, end_t, max_frames=max(8, count * 5))
        scored: list[tuple[float, np.ndarray]] = []
        for _t, blob in pairs:
            arr = np.frombuffer(blob, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            scored.append((sharpness_of(img, roi), img))
        # Only use the live frame if it is still inside the visit (not empty post-roll)
        with self._lock:
            latest_t = self._latest_t
            hero = None if self._latest is None else self._latest
        if hero is not None and start_t <= latest_t <= end_t + 0.15:
            scored.append((sharpness_of(hero, roi), hero.copy()))
        scored.sort(key=lambda x: -x[0])
        out: list[str] = []
        keep = scored[: max(1, min(int(count), 6))]
        for i, (sc, img) in enumerate(keep):
            name = still_dir / (f"{stem}.jpg" if i == 0 else f"{stem}_{i:02d}.jpg")
            cv2.imwrite(
                str(name), img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
            )
            out.append(str(name.relative_to(root)))
            log.info("Close-up still %s sharp=%.0f %dx%d", name.name, sc, img.shape[1], img.shape[0])

        ports = list(portraits or [])
        if not ports:
            ports = self.take_portraits()
        for i, crop in enumerate(ports[:4]):
            raw_name = still_dir / f"{stem}_bird_{i:02d}_raw.jpg"
            cv2.imwrite(
                str(raw_name),
                crop,
                [int(cv2.IMWRITE_JPEG_QUALITY), max(94, int(quality))],
            )
            try:
                from birdwatch.image_enhance import enhance_closeup_portrait

                crop_out = enhance_closeup_portrait(
                    crop, target_side=int(self.c.portrait_side or 1280)
                )
            except Exception:
                crop_out = crop
            name = still_dir / f"{stem}_bird_{i:02d}.jpg"
            cv2.imwrite(
                str(name),
                crop_out,
                [int(cv2.IMWRITE_JPEG_QUALITY), max(94, int(quality))],
            )
            rel = str(name.relative_to(root))
            if rel not in out:
                out.append(rel)
            raw_rel = str(raw_name.relative_to(root))
            if raw_rel not in out:
                out.append(raw_rel)
        return out

    def save_visit_video(
        self,
        video_dir: Path,
        *,
        stem: str,
        start_t: float,
        end_t: float,
        root: Path | None = None,
        fps: float | None = None,
        crf: int | None = None,
        max_sec: float | None = None,
    ) -> str | None:
        """Encode the close-up JPEG ring to H.264. Returns a data-relative path."""
        import tempfile

        video_dir.mkdir(parents=True, exist_ok=True)
        root = root or self.cfg.root
        max_sec = float(max_sec if max_sec is not None else (self.c.video_max_sec or 12.0))
        span = max(0.4, end_t - start_t)
        if span > max_sec:
            start_t = end_t - max_sec
        target_fps = float(fps if fps is not None else (self.c.video_fps or 15.0))
        crf = int(crf if crf is not None else (self.c.video_crf or 18))
        pairs = self.window_jpegs_dense(
            start_t,
            end_t,
            target_fps=target_fps,
            max_frames=int(max_sec * target_fps) + 8,
        )
        if len(pairs) < 8:
            log.info("Close-up video skipped — only %d frames", len(pairs))
            return None
        if len(pairs) >= 2:
            dt = pairs[-1][0] - pairs[0][0]
            use_fps = max(5.0, min(30.0, (len(pairs) - 1) / max(0.2, dt)))
        else:
            use_fps = target_fps
        out = video_dir / f"{stem}.mp4"
        try:
            with tempfile.TemporaryDirectory(prefix="bw_cuvid_") as td:
                tdir = Path(td)
                for i, (_t, blob) in enumerate(pairs):
                    (tdir / f"{i:04d}.jpg").write_bytes(blob)
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-framerate",
                    f"{use_fps:.3f}",
                    "-start_number",
                    "0",
                    "-i",
                    str(tdir / "%04d.jpg"),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    str(max(16, min(26, crf))),
                    "-pix_fmt",
                    "yuv420p",
                    "-profile:v",
                    "main",
                    "-movflags",
                    "+faststart",
                    str(out),
                ]
                r = subprocess.run(cmd, check=False, capture_output=True, timeout=90)
                if r.returncode != 0 or not out.is_file() or out.stat().st_size < 1000:
                    err = (r.stderr or b"").decode("utf-8", "ignore")[-400:]
                    log.warning("Close-up ffmpeg failed rc=%s %s", r.returncode, err)
                    return None
        except Exception:
            log.exception("Close-up video export failed")
            return None
        log.info(
            "Close-up video %s (%d frames @ %.1ffps, %.1fs, %.0fKB)",
            out.name,
            len(pairs),
            use_fps,
            max(0.0, pairs[-1][0] - pairs[0][0]),
            out.stat().st_size / 1024.0,
        )
        return str(out.relative_to(root))

    def crop_detection(
        self, bgr: np.ndarray, det: Detection, *, margin: float | None = None
    ) -> np.ndarray | None:
        h, w = bgr.shape[:2]
        m = float(self.c.crop_margin if margin is None else margin)
        bw = max(8.0, det.w)
        bh = max(8.0, det.h)
        cx, cy = det.cx, det.cy
        side = max(bw, bh) * (1.0 + m)
        x1 = int(max(0, cx - side / 2))
        y1 = int(max(0, cy - side / 2))
        x2 = int(min(w, cx + side / 2))
        y2 = int(min(h, cy + side / 2))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return None
        return bgr[y1:y2, x1:x2].copy()

    def _orient(self, frame: np.ndarray) -> np.ndarray:
        rot = float(self.c.rotate or 0) % 360.0
        if abs(rot) < 0.4:
            pass
        elif abs(rot - 180.0) < 0.4:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif abs(rot - 90.0) < 0.4:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif abs(rot - 270.0) < 0.4:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            h, w = frame.shape[:2]
            # Positive degrees clockwise to match "tilt a bit more" intuition.
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -rot, 1.0)
            frame = cv2.warpAffine(
                frame,
                M,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
        if self.c.flip_h:
            frame = cv2.flip(frame, 1)
        if self.c.flip_v:
            frame = cv2.flip(frame, 0)
        return frame

    def _apply_controls(self, dev: str) -> None:
        ctrls: dict[str, int] = {}
        hz = int(self.c.power_line_hz or 0)
        if hz == 60:
            ctrls["power_line_frequency"] = 2
        elif hz == 50:
            ctrls["power_line_frequency"] = 1
        if self.c.autofocus and not self.c.focus_lock:
            ctrls["focus_automatic_continuous"] = 1
        else:
            ctrls["focus_automatic_continuous"] = 0
            if self._focus_value is not None:
                ctrls["focus_absolute"] = int(self._focus_value)
        if self.c.sharpness is not None:
            ctrls["sharpness"] = int(self.c.sharpness)
        if ctrls:
            _v4l2_set(dev, **ctrls)

    def _open(self, dev: str) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        fourcc = _fourcc_int(self.c.fourcc)
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.c.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.c.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.c.fps))
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self._apply_controls(dev)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.c.width)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.c.height)
        self._size = (w, h)
        self._fourcc = _fourcc_str(int(cap.get(cv2.CAP_PROP_FOURCC) or 0))
        log.info(
            "Close-up opened %s %dx%d %s @ %.0f (rotate=%.1f focus=%s)",
            dev,
            w,
            h,
            self._fourcc,
            cap.get(cv2.CAP_PROP_FPS) or 0,
            float(self.c.rotate or 0),
            self._focus_value,
        )
        return cap

    def _annotate_live(self, view: np.ndarray, src_hw: tuple[int, int]) -> np.ndarray:
        out = view
        sh, sw = src_hw
        dh, dw = out.shape[:2]
        sx = dw / float(sw) if sw else 1.0
        sy = dh / float(sh) if sh else 1.0
        x, y, bw, bh = _clamp_roi(list(self.c.focus_roi or []))
        x1, y1 = int(x * dw), int(y * dh)
        x2, y2 = int((x + bw) * dw), int((y + bh) * dh)
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 180, 255), 1)
        cv2.putText(
            out,
            "sip focus",
            (x1 + 4, max(16, y1 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (40, 180, 255),
            1,
            cv2.LINE_AA,
        )
        with self._lock:
            dets = list(self._dets)
        for d in dets:
            bx1, by1 = int(d.x1 * sx), int(d.y1 * sy)
            bx2, by2 = int(d.x2 * sx), int(d.y2 * sy)
            color = (40, 220, 90) if d.label == "bird" else (40, 200, 220)
            cv2.rectangle(out, (bx1, by1), (bx2, by2), color, 2)
            cv2.putText(
                out,
                f"{d.label} {d.conf:.2f}",
                (bx1, max(16, by1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        chip = (
            f"f{self._focus_value if self._focus_value is not None else '?'}  "
            f"s{self._focus_sharp:.0f}  {self._focus_state}"
            f"{'  BIRD' if any(d.label == 'bird' for d in dets) else ''}"
        )
        cv2.rectangle(out, (8, 8), (min(dw - 8, 8 + 9 * len(chip)), 30), (0, 0, 0), -1)
        cv2.putText(
            out,
            chip,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 255, 200),
            1,
            cv2.LINE_AA,
        )
        return out

    def _encode_live(self, frame: np.ndarray) -> None:
        max_w = int(self.c.live_max_w or 960)
        q = int(self.c.live_quality or 70)
        h, w = frame.shape[:2]
        view = frame
        if w > max_w:
            scale = max_w / float(w)
            view = cv2.resize(
                frame,
                (max_w, max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        try:
            view = self._annotate_live(view, (h, w))
        except Exception:
            pass
        ok, buf = cv2.imencode(
            ".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), max(40, min(90, q))]
        )
        if ok:
            with self._lock:
                self._jpeg_live = buf.tobytes()

    def _encode_full(self, frame: np.ndarray) -> bytes | None:
        q = int(self.c.jpeg_quality or 88)
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), max(70, min(95, q))]
        )
        if not ok:
            return None
        blob = buf.tobytes()
        with self._lock:
            self._jpeg_full = blob
        return blob

    def _wait_frame(self, newer_than: float, timeout: float = 0.45) -> np.ndarray | None:
        deadline = time.time() + timeout
        while time.time() < deadline and not self._stop.is_set():
            with self._lock:
                t = self._latest_t
                fr = self._latest
            if fr is not None and t > newer_than:
                return fr
            time.sleep(0.02)
        with self._lock:
            return None if self._latest is None else self._latest

    def _score_current_roi(self) -> float:
        fr = self.latest_bgr()
        if fr is None:
            return 0.0
        return sharpness_of(fr, list(self.c.focus_roi or []))

    def _sample_focus(self, value: int, *, box: list[float] | None = None) -> float:
        """Set focus, wait for the lens, score a frame captured after the move."""
        t0 = time.time()
        self.set_focus(value, persist=False)
        # C922 lens needs ~200ms; also skip the pre-move buffered frame.
        time.sleep(0.20)
        fr = self._wait_frame(t0 + 0.16, timeout=0.45)
        if fr is None:
            return -1.0
        return sharpness_of(fr, box if box is not None else list(self.c.focus_roi or []))

    def _focus_loop(self) -> None:
        """Lock sip-plane focus. Continuous C922 AF hunts the porch, not the bird."""
        while not self._stop.is_set():
            if not self._live or not self._device:
                self._stop.wait(0.4)
                continue
            want_lock = bool(self.c.focus_lock) and not bool(self.c.autofocus)
            if not want_lock:
                self._focus_state = "af-on"
                self._stop.wait(1.0)
                continue
            if self._focus_value is None or self._calibrate_evt.is_set():
                self._calibrate_evt.clear()
                try:
                    self._calibrate()
                except Exception:
                    log.exception("Close-up focus calibrate failed")
                    self._focus_state = "error"
            else:
                self._focus_state = "locked"
                # Sample ROI sharpness for the HUD
                self._focus_sharp = self._score_current_roi()
            # Wait for a calibrate request (or periodic re-score)
            triggered = self._calibrate_evt.wait(2.5)
            if triggered:
                continue

    def _calibrate(self) -> None:
        if not self._device:
            return
        self._focus_state = "calibrating"
        log.info("Close-up focus sweep on sip ROI %s", list(self.c.focus_roi or []))
        _v4l2_set(self._device, focus_automatic_continuous=0)
        time.sleep(0.15)
        coarse = list(range(_FOCUS_MIN, _FOCUS_MAX + 1, 15))
        best_f, best_s = 0, -1.0
        for f in coarse:
            if self._stop.is_set():
                return
            sc = self._sample_focus(f)
            if sc > best_s:
                best_s, best_f = sc, f
            self._focus_state = f"cal {f}"
            self._focus_sharp = sc
        # Fine pass around the peak
        lo = max(_FOCUS_MIN, best_f - 20)
        hi = min(_FOCUS_MAX, best_f + 20)
        for f in range(lo, hi + 1, _FOCUS_STEP):
            if self._stop.is_set():
                return
            sc = self._sample_focus(f)
            if sc > best_s:
                best_s, best_f = sc, f
            self._focus_sharp = sc
        self.set_focus(best_f, persist=True)
        self._focus_sharp = best_s
        self._focus_state = "locked"
        log.info("Close-up focus locked at %s (roi sharp=%.1f)", best_f, best_s)

    def hunt_around(self, box: list[float] | None = None) -> int | None:
        """Tiny ±focus peek using a bird box. Call only while the bird hovers."""
        if not self._device or self._focus_value is None:
            return None
        if self._focus_state == "calibrating":
            return self._focus_value
        center = int(self._focus_value)
        box = box or list(self.c.focus_roi or [])
        best_f, best_s = center, -1.0
        self._focus_state = "hunt"
        for f in (center - 10, center - 5, center, center + 5, center + 10):
            if f < _FOCUS_MIN or f > _FOCUS_MAX:
                continue
            sc = self._sample_focus(f, box=box)
            if sc > best_s:
                best_s, best_f = sc, f
        self.set_focus(best_f, persist=True)
        self._focus_sharp = best_s
        self._focus_state = "locked"
        log.info("Close-up hunt locked %s→%s sharp=%.1f", center, best_f, best_s)
        return best_f

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            dev = find_closeup_device(self.c.device, self.c.match)
            if not dev:
                self._error = "no UVC device"
                self._live = False
                log.warning("Close-up camera not found — retrying")
                self._stop.wait(5.0)
                continue
            self._device = dev
            cap = self._open(dev)
            if cap is None:
                self._error = f"open failed: {dev}"
                self._live = False
                log.warning("Close-up open failed on %s", dev)
                self._stop.wait(min(8.0, backoff))
                backoff = min(12.0, backoff * 1.6)
                continue
            backoff = 1.0
            self._error = None
            n = 0
            t0 = time.time()
            last_ring = 0.0
            last_live = 0.0
            misses = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                now = time.time()
                if not ok or frame is None:
                    misses += 1
                    if misses >= 30:
                        log.warning("Close-up read stalled on %s — reopening", dev)
                        break
                    time.sleep(0.02)
                    continue
                misses = 0
                frame = self._orient(frame)
                with self._lock:
                    self._latest = frame
                    self._latest_t = now
                self._live = True
                n += 1
                if now - t0 >= 1.0:
                    self._fps = n / max(0.001, now - t0)
                    n = 0
                    t0 = now
                live_period = 0.28 if self._hot else 0.50
                ring_period = 1.0 / (
                    20.0 if self._hot else max(4.0, float(self.c.ring_fps or 12.0))
                )
                if now - last_live >= live_period:
                    last_live = now
                    try:
                        self._encode_live(frame)
                    except Exception:
                        log.debug("closeup live jpeg failed", exc_info=True)
                if now - last_ring >= ring_period:
                    last_ring = now
                    try:
                        blob = self._encode_full(frame)
                        if blob:
                            self.ring.append(blob, now)
                            self._keep_visit_frame(blob, now)
                    except Exception:
                        log.debug("closeup ring jpeg failed", exc_info=True)
                self._frame_count += 1
            try:
                cap.release()
            except Exception:
                pass
            self._live = False
            if not self._stop.is_set():
                self._stop.wait(1.5)
