"""CPU-conscious bird/motion detection with auto-zoom crop tracking."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from birdwatch.config import Settings

log = logging.getLogger(__name__)

# COCO class id for bird
COCO_BIRD = 14


@dataclass(slots=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    label: str = "bird"

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    def as_int(self) -> tuple[int, int, int, int]:
        return int(self.x1), int(self.y1), int(self.x2), int(self.y2)


class BirdDetector:
    """YOLO-ONNX when available; motion fallback always works offline."""

    def __init__(self, settings: Settings) -> None:
        self.cfg = settings.vision
        self._session = None
        self._input_name = None
        self._input_shape: tuple[int, int] = (640, 640)
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=400, varThreshold=64, detectShadows=False
        )
        self._bg_feeder: dict[str, cv2.BackgroundSubtractor] = {}
        self._frame_i = 0
        self._warmup_left = 40  # longer outdoor warmup against wind/leaves
        self._feeder_warmup = 20
        self._last_dets: list[Detection] = []
        self._zoom_box: np.ndarray | None = None  # [x1,y1,x2,y2] float
        self._night_mode = False
        self._infer_lock = threading.Lock()
        self._last_frame_hw: tuple[int, int] = (1080, 1920)
        self._last_infer_ms: float = 0.0
        self._prev_feeder_gray: dict[str, np.ndarray] = {}
        self._depth_bg: np.ndarray | None = None
        self._depth_warmup = 20
        self.last_depth_mm: float | None = None
        self._depth_thumb: np.ndarray | None = None
        self._load_model()

    def _load_model(self) -> None:
        path = Path(self.cfg.model_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        if not path.exists():
            log.warning(
                "Vision model missing at %s — using motion-only detection. "
                "Run scripts/download_models.py when ready.",
                path,
            )
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2  # leave cores for capture/encode
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Prevent multi‑GB permanent arenas (same hang as audio ONNX)
            opts.enable_mem_pattern = False
            opts.enable_cpu_mem_arena = False
            self._session = ort.InferenceSession(
                str(path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            shape = inp.shape
            # NCHW
            if len(shape) == 4:
                h = shape[2] if isinstance(shape[2], int) else 640
                w = shape[3] if isinstance(shape[3], int) else 640
                self._input_shape = (h, w)
            log.info("Loaded ONNX detector %s input=%s", path.name, self._input_shape)
        except Exception:
            log.exception("Failed to load ONNX model; motion only")
            self._session = None

    def process(
        self,
        bgr: np.ndarray,
        depth: object | None = None,
    ) -> tuple[list[Detection], np.ndarray | None]:
        """
        Returns (detections, zoomed_bgr or None).
        Runs full detect every N frames; reuses last boxes otherwise for FPS.
        ``depth`` is an optional DepthShmFrame from the Kinect grabber.
        """
        self._frame_i += 1
        h, w = bgr.shape[:2]
        self._last_frame_hw = (h, w)
        night = self._night_mode
        # Night IR: motion-only (YOLO on gray IR wastes CPU and rarely helps)
        every = max(1, self.cfg.detect_every_n_frames)
        if night:
            every = max(every, 2)
        run = (self._frame_i % every) == 0
        if run:
            t0 = time.perf_counter()
            dets: list[Detection] = []
            if self._session and not night:
                # Feeder ROIs first (ignore bright lawn); rare full-frame pass
                dets = self._detect_yolo_feeders(bgr)
            # Motion for HUD / night / feeder promote
            if self.cfg.motion_enabled:
                motion = self._detect_motion(bgr)
                if dets:
                    birds = [d for d in dets if d.label == "bird"]
                    for m in motion:
                        if not any(_iou(m, b) > 0.3 for b in birds):
                            dets.append(m)
                    if not birds:
                        dets = motion + dets
                else:
                    dets = motion
            # Port-local motion / frame-diff (ignores lawn without a backdrop)
            if not night and getattr(self.cfg, "hummingbird_mode", True):
                dets.extend(self._detect_feeder_local(bgr))
            if depth is not None:
                dets.extend(self._detect_feeder_depth(bgr, depth, night=night))
            self._last_dets = dets
            ms = (time.perf_counter() - t0) * 1000
            self._last_infer_ms = ms
            # ROI path is cheap — keep every_n at 1–2 for hummers
            if not night:
                floor = 1
                ceil = 2 if getattr(self.cfg, "hummingbird_mode", True) else 4
                if ms > self.cfg.max_inference_ms * 1.45:
                    self.cfg.detect_every_n_frames = min(
                        ceil, self.cfg.detect_every_n_frames + 1
                    )
                elif ms < self.cfg.max_inference_ms * 0.55:
                    self.cfg.detect_every_n_frames = max(
                        floor, self.cfg.detect_every_n_frames - 1
                    )
        dets = self._last_dets
        # Optional: hide motion boxes from HUD list while still computing them for night
        show = dets
        if not getattr(self.cfg, "show_motion_boxes", True):
            show = [
                d
                for d in dets
                if d.label in ("bird", "feeder_depth", "feeder_motion")
            ]

        zoom = None
        if self.cfg.auto_zoom.enabled:
            zoom_cands = self._zoom_candidates(dets, night=getattr(self, "_night_mode", False))
            if zoom_cands:
                best = max(zoom_cands, key=lambda d: d.conf * min(d.w * d.h, 1e6))
                zoom = self._auto_zoom(bgr, best)
            else:
                # Decay sticky zoom box so we don't stay locked on a false positive
                self._zoom_box = None
        return show, zoom

    def set_night_mode(self, night: bool) -> None:
        night = bool(night)
        if night != self._night_mode:
            # Day↔night (color↔IR) looks totally different — reset BG model
            self._bg = cv2.createBackgroundSubtractorMOG2(
                history=500 if night else 400,
                varThreshold=80 if night else 64,
                detectShadows=False,
            )
            self._bg_feeder = {}
            self._warmup_left = 50 if night else 40
            self._feeder_warmup = 20
            self._prev_feeder_gray = {}
            self._depth_bg = None
            self._depth_warmup = 20
            self.last_depth_mm = None
            self._last_dets = []
            self._zoom_box = None
            log.info("Vision night_mode=%s — background model reset", night)
        self._night_mode = night

    def _zoom_candidates(self, dets: list[Detection], *, night: bool) -> list[Detection]:
        """Outdoor day: birds only. Night: optional compact motion."""
        az = self.cfg.auto_zoom
        min_c = float(getattr(az, "min_confidence", 0.45))
        max_frac = float(getattr(az, "max_box_frac", 0.12))
        out: list[Detection] = []
        # Frame size unknown here — filter by relative size in _auto_zoom caller needs h,w
        # Use absolute area filter with typical 1080p later; soft filter here
        for d in dets:
            if d.conf < min_c:
                continue
            if getattr(az, "bird_only", True) and not night:
                # Do not zoom on motion/depth — those lock onto the red bottle
                if d.label != "bird":
                    continue
                # Bottle-sized / speckle boxes
                if min(d.w, d.h) < 12 or d.w * d.h > 22000:
                    continue
                if d.h > d.w * 1.25 and d.h > 90:
                    continue
            elif night:
                # night: bird always; motion if zoom_on_motion
                if d.label == "motion" and not getattr(
                    self.cfg.night_ir, "zoom_on_motion", True
                ):
                    continue
                if d.label not in ("bird", "motion"):
                    continue
            else:
                if d.label != "bird":
                    continue
            out.append(d)
        return out

    def annotate(
        self,
        bgr: np.ndarray,
        dets: Sequence[Detection],
        *,
        src_hw: tuple[int, int] | None = None,
    ) -> np.ndarray:
        out = bgr.copy()
        sx = sy = 1.0
        if src_hw:
            sh, sw = src_hw
            dh, dw = out.shape[:2]
            if sh > 0 and sw > 0 and (sh != dh or sw != dw):
                sx = dw / float(sw)
                sy = dh / float(sh)
                dets = [
                    Detection(
                        x1=d.x1 * sx,
                        y1=d.y1 * sy,
                        x2=d.x2 * sx,
                        y2=d.y2 * sy,
                        conf=d.conf,
                        label=d.label,
                    )
                    for d in dets
                ]
        # Draw feeder ROIs so dual-feeder setup is calibratable on HUD
        rois = getattr(self.cfg, "feeder_rois", None)
        if (
            rois is not None
            and getattr(rois, "enabled", False)
            and getattr(rois, "draw_on_hud", True)
            and not self._night_mode
        ):
            h, w = out.shape[:2]
            for z in getattr(rois, "zones", []) or []:
                box = list(getattr(z, "box", None) or [])
                if len(box) < 4:
                    continue
                x, y, bw, bh = [float(v) for v in box[:4]]
                x1, y1 = int(x * w), int(y * h)
                x2, y2 = int((x + bw) * w), int((y + bh) * h)
                cv2.rectangle(out, (x1, y1), (x2, y2), (255, 180, 40), 2)
                cv2.putText(
                    out,
                    str(getattr(z, "name", "feeder")),
                    (x1 + 4, max(18, y1 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 200, 80),
                    2,
                    cv2.LINE_AA,
                )
        for d in dets:
            x1, y1, x2, y2 = d.as_int()
            # Bird = green, feeder motion = amber, other motion = cyan
            if d.label == "bird":
                color = (40, 220, 90)
            elif d.label == "feeder_depth":
                color = (220, 40, 220)
            elif d.label == "feeder_motion":
                color = (40, 180, 220)
            else:
                color = (220, 200, 40)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                out,
                f"{d.label} {d.conf:.2f}",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        if self._zoom_box is not None:
            zb = self._zoom_box
            if sx != 1.0 or sy != 1.0:
                zb = zb * np.array([sx, sy, sx, sy], dtype=np.float32)
            x1, y1, x2, y2 = zb.astype(int)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 140, 255), 2)
            cv2.putText(
                out,
                "zoom",
                (x1, min(out.shape[0] - 8, y2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 140, 255),
                1,
                cv2.LINE_AA,
            )
        # Always show a small status chip so HUD is never blank
        cv2.rectangle(out, (8, 8), (210, 36), (0, 0, 0), -1)
        cv2.putText(
            out,
            f"dets:{len(dets)}",
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 255, 200),
            2,
            cv2.LINE_AA,
        )
        thumb = self._depth_thumb
        if thumb is not None and thumb.size:
            th, tw = thumb.shape[:2]
            y0, x0 = 8, out.shape[1] - tw - 8
            if x0 > 0 and y0 + th < out.shape[0]:
                out[y0 : y0 + th, x0 : x0 + tw] = thumb
                label = "depth"
                if self.last_depth_mm:
                    label = f"depth {self.last_depth_mm/1000:.2f}m"
                cv2.putText(
                    out,
                    label,
                    (x0, y0 + th + 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (220, 80, 220),
                    1,
                    cv2.LINE_AA,
                )
        return out

    def _auto_zoom(
        self, bgr: np.ndarray, det: Detection, *, live: bool = True
    ) -> np.ndarray | None:
        h, w = bgr.shape[:2]
        max_frac = float(getattr(self.cfg.auto_zoom, "max_box_frac", 0.12))
        if (det.w * det.h) > (w * h * max_frac):
            # Giant box = tree/sky false positive — skip zoom
            return None
        if det.w < 8 or det.h < 8:
            return None
        margin = float(self.cfg.auto_zoom.margin)
        bw, bh = det.w, det.h
        # Tiny hummingbirds: slightly tighter crop so more pixels are the bird
        if max(bw, bh) < 70:
            margin = max(0.35, margin * 0.72)
        side = max(bw, bh, self.cfg.auto_zoom.min_box_side)
        side = side * (1.0 + margin * 2)
        # square crop centered on detection
        cx, cy = det.cx, det.cy
        x1 = cx - side / 2
        y1 = cy - side / 2
        x2 = cx + side / 2
        y2 = cy + side / 2
        # clamp
        if x1 < 0:
            x2 -= x1
            x1 = 0
        if y1 < 0:
            y2 -= y1
            y1 = 0
        if x2 > w:
            x1 -= x2 - w
            x2 = w
        if y2 > h:
            y1 -= y2 - h
            y2 = h
        x1, y1 = max(0, x1), max(0, y1)
        box = np.array([x1, y1, x2, y2], dtype=np.float32)
        if live:
            alpha = self.cfg.auto_zoom.ema_alpha
            if self._zoom_box is None:
                self._zoom_box = box
            else:
                self._zoom_box = alpha * box + (1 - alpha) * self._zoom_box
            zx1, zy1, zx2, zy2 = self._zoom_box.astype(int)
        else:
            zx1, zy1, zx2, zy2 = box.astype(int)
        zx1, zy1 = max(0, zx1), max(0, zy1)
        zx2, zy2 = min(w, zx2), min(h, zy2)
        crop = bgr[zy1:zy2, zx1:zx2]
        if crop.size == 0:
            return bgr
        if live:
            try:
                from birdwatch.image_enhance import outdoor_balance

                crop = outdoor_balance(crop, strength=0.55)
            except Exception:
                pass
            target = int(getattr(self.cfg.auto_zoom, "live_side", 640) or 640)
            ch, cw = crop.shape[:2]
            m = max(ch, cw)
            if m < target:
                scale = target / m
                crop = cv2.resize(
                    crop,
                    (int(cw * scale), int(ch * scale)),
                    interpolation=cv2.INTER_CUBIC,
                )
                blur = cv2.GaussianBlur(crop, (0, 0), 0.9)
                crop = cv2.addWeighted(crop, 1.30, blur, -0.30, 0)
            elif m > target:
                scale = target / m
                crop = cv2.resize(
                    crop,
                    (int(cw * scale), int(ch * scale)),
                    interpolation=cv2.INTER_AREA,
                )
        else:
            # Native crop for gallery export — do not upscale/downscale here.
            cap = max(
                int(getattr(self.cfg.auto_zoom, "export_side", 960) or 960),
                960,
            )
            ch, cw = crop.shape[:2]
            if max(ch, cw) > cap * 1.5:
                scale = (cap * 1.5) / float(max(ch, cw))
                crop = cv2.resize(
                    crop,
                    (max(1, int(cw * scale)), max(1, int(ch * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            crop = np.ascontiguousarray(crop)
        return crop

    def zoom_from_frame(
        self, bgr: np.ndarray, det: Detection, *, live: bool = False
    ) -> np.ndarray | None:
        """Public helper: crop for a detection (export uses native, live uses HUD size)."""
        return self._auto_zoom(bgr, det, live=live)

    def harvest_zooms(
        self,
        frames: list[tuple[float, np.ndarray]],
        *,
        max_samples: int = 24,
        min_conf: float | None = None,
    ) -> list[np.ndarray]:
        """
        Re-scan a short clip for bird boxes and return enhanced zoom crops.
        Used when audio triggers a save so we still get a tight hummingbird photo.
        """
        if not frames or self._session is None:
            return []
        thr = float(
            min_conf
            if min_conf is not None
            else getattr(self.cfg.auto_zoom, "min_confidence", 0.35)
        )
        max_samples = max(1, min(int(max_samples), 16))
        step = max(1, len(frames) // max_samples)
        zooms: list[np.ndarray] = []

        for i in range(0, len(frames), step):
            _t, bgr = frames[i]
            if bgr is None or getattr(bgr, "size", 0) == 0:
                continue
            # Feeder ROI path — full-frame YOLO misses tiny hummers on 1080p porch
            try:
                dets = self._detect_yolo_feeders(bgr)
            except Exception:
                try:
                    dets = self._detect_yolo(bgr)
                except Exception:
                    continue
            birds = [d for d in dets if d.label == "bird" and d.conf >= thr]
            if not birds:
                continue
            # Prefer smaller boxes (hummingbirds) when conf similar
            def _score(d: Detection) -> float:
                area = max(1.0, d.w * d.h)
                # favor high conf and compact subjects
                return float(d.conf) * 1000.0 + (1.0 / area) * 50.0

            best = max(birds, key=_score)
            z = self._auto_zoom(bgr, best, live=False)
            if z is not None and z.size:
                zooms.append(z)
            if len(zooms) >= max_samples:
                break
        return zooms

    def _detect_motion(self, bgr: np.ndarray) -> list[Detection]:
        # Work on downscaled frame for CPU
        small = cv2.resize(bgr, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        night = self._night_mode
        # Learning rate higher during warmup
        lr = 0.08 if self._warmup_left > 0 else -1
        if self._warmup_left > 0:
            self._warmup_left -= 1
            self._bg.apply(small, learningRate=lr)
            return []
        # Night IR: slightly faster BG adapt so slow light flicker is absorbed
        bg_lr = 0.003 if night else 0.001
        fg = self._bg.apply(small, learningRate=bg_lr)
        fg = cv2.medianBlur(fg, 5)
        thr_val = 200 if night else 220
        _, thr = cv2.threshold(fg, thr_val, 255, cv2.THRESH_BINARY)
        ksz = (5, 5) if night else (3, 3)
        thr = cv2.morphologyEx(
            thr, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksz)
        )
        if night:
            thr = cv2.morphologyEx(
                thr,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
        contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: list[Detection] = []
        scale = 2.0
        min_area = (
            float(self.cfg.night_ir.motion_min_area)
            if night
            else float(self.cfg.motion_min_area)
        )
        max_frac = 0.05 if night else 0.08
        frame_area = float(bgr.shape[0] * bgr.shape[1])
        gray_full = (
            cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        )
        for c in contours:
            area = cv2.contourArea(c) * (scale * scale)
            if area < min_area:
                continue
            # Reject large wind/tree motion
            if area > frame_area * max_frac:
                continue
            x, y, w, h = cv2.boundingRect(c)
            # Prefer compact blobs (birds/animals) over wide foliage strips
            aspect = max(w, h) / max(1, min(w, h))
            if aspect > (2.8 if night else 3.5):
                continue
            # Too flat or too thin
            if w < (8 if night else 6) or h < (8 if night else 6):
                continue

            x1 = int(x * scale)
            y1 = int(y * scale)
            x2 = int((x + w) * scale)
            y2 = int((y + h) * scale)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(bgr.shape[1], x2), min(bgr.shape[0], y2)
            roi = gray_full[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            # --- False-positive guards ---
            # Visible-light feeder glare (color night fallback): hot saturated blob
            mean_v = float(np.mean(roi))
            max_v = float(np.max(roi))
            if not night:
                # day: ignore tiny bright specular highlights
                if mean_v > 220 and area < min_area * 3:
                    continue
            else:
                # Night IR / residual color: reject pure glare (very bright, tiny/compact)
                # and static-looking high-intensity feeder reflections.
                if max_v > 245 and mean_v > 200 and area < min_area * 2.5:
                    continue
                if mean_v > 230 and area < min_area * 4:
                    continue
                # IR noise speckles: very high local std with tiny area
                if area < min_area * 1.5 and float(np.std(roi)) > 70 and mean_v > 180:
                    continue

            conf = min(0.75, 0.30 + area / 12000.0)
            # Prefer mid-tone moving bodies over pure white glints
            if night and 40 < mean_v < 200:
                conf = min(0.85, conf + 0.08)

            label = "motion"
            # Compact in-ROI motion can arm a sip clip (tight port boxes only).
            if not night and getattr(self.cfg, "hummingbird_mode", True):
                fh, fw = bgr.shape[:2]
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                in_feeder_zone = self._point_in_feeder_rois(cx, cy, fw, fh)
                compact = aspect <= 2.2 and 80 <= area <= frame_area * 0.02
                body_tone = 12 <= mean_v <= 205
                if in_feeder_zone and compact and body_tone:
                    label = "feeder_motion"
                    conf = min(
                        0.50, 0.22 + area / 18000.0 + (0.08 if mean_v < 150 else 0)
                    )

            dets.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    conf=conf,
                    label=label,
                )
            )
        # keep top 5 (day feeder soft-birds + motion)
        dets.sort(key=lambda d: d.conf, reverse=True)
        return dets[:5]

    def _detect_feeder_local(self, bgr: np.ndarray) -> list[Detection]:
        """
        MOG2 + frame-diff only on feeder crops so lawn/trees cannot arm clips
        (no backdrop board available).
        """
        h, w = bgr.shape[:2]
        rects = self._feeder_zone_rects(w, h)
        if not rects:
            return []
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        dets: list[Detection] = []
        frame_area = float(h * w)
        for name, x0, y0, tw, th in rects:
            crop = gray[y0 : y0 + th, x0 : x0 + tw]
            if crop.size == 0:
                continue
            bg = self._bg_feeder.get(name)
            if bg is None:
                bg = cv2.createBackgroundSubtractorMOG2(
                    history=180, varThreshold=48, detectShadows=False
                )
                self._bg_feeder[name] = bg
            if self._feeder_warmup > 0:
                bg.apply(crop, learningRate=0.12)
                self._prev_feeder_gray[name] = crop.copy()
                continue
            fg = bg.apply(crop, learningRate=0.004)
            _, thr = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
            thr = cv2.medianBlur(thr, 3)
            # Wing flicker: absdiff even when hover is absorbed by MOG2
            prev = self._prev_feeder_gray.get(name)
            if prev is not None and prev.shape == crop.shape:
                diff = cv2.absdiff(crop, prev)
                _, dthr = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
                thr = cv2.bitwise_or(thr, dthr)
            self._prev_feeder_gray[name] = crop.copy()
            contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = float(cv2.contourArea(c))
                if area < 50 or area > frame_area * 0.015:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                aspect = max(bw, bh) / max(1, min(bw, bh))
                if aspect > 2.2 or bw < 5 or bh < 5:
                    continue
                dets.append(
                    Detection(
                        x1=float(x0 + x),
                        y1=float(y0 + y),
                        x2=float(x0 + x + bw),
                        y2=float(y0 + y + bh),
                        conf=min(0.48, 0.20 + area / 14000.0),
                        label="feeder_motion",
                    )
                )
        if self._feeder_warmup > 0:
            self._feeder_warmup -= 1
        dets.sort(key=lambda d: d.conf, reverse=True)
        return dets[:4]

    def _detect_feeder_depth(
        self, bgr: np.ndarray, depth: object, *, night: bool
    ) -> list[Detection]:
        """
        Compact blobs closer than the static depth background, inside feeder ROIs.

        Sunlit lawn is 0 mm (invalid) on Kinect v2, so this naturally ignores
        the yard. A hover in front of the bottle is 25–220 mm closer than bg.
        """
        dcfg = getattr(self.cfg, "depth", None)
        if dcfg is None or not getattr(dcfg, "enabled", True):
            return []
        aligned = getattr(depth, "aligned", None)
        native = getattr(depth, "native", None)
        fh, fw = bgr.shape[:2]
        if aligned is not None and getattr(aligned, "size", 0) and not night:
            plane = np.asarray(aligned, dtype=np.uint16)
        elif native is not None and getattr(native, "size", 0):
            native_u = np.asarray(native, dtype=np.uint16)
            if night and abs(fh - native_u.shape[0]) < 8 and abs(fw - native_u.shape[1]) < 8:
                plane = native_u  # IR is 512x424 — 1:1 with depth
            else:
                plane = _approx_align_depth(native_u)
        else:
            return []
        dh, dw = plane.shape[:2]
        # Colorize a tiny HUD chip (valid pixels 0.5–2.5 m)
        try:
            vis = plane.astype(np.float32)
            valid = vis > 0
            col = np.zeros((dh, dw, 3), dtype=np.uint8)
            if np.any(valid):
                norm = np.clip((vis - 500.0) / 2000.0, 0.0, 1.0)
                hue = (1.0 - norm) * 120.0  # near = magenta-ish via HSV
                hsv = np.zeros((dh, dw, 3), dtype=np.uint8)
                hsv[..., 0] = (hue).astype(np.uint8)
                hsv[..., 1] = 200
                hsv[..., 2] = np.where(valid, 220, 30).astype(np.uint8)
                col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            self._depth_thumb = cv2.resize(col, (160, 90), interpolation=cv2.INTER_NEAREST)
        except Exception:
            self._depth_thumb = None

        min_mm = int(getattr(dcfg, "min_mm", 700))
        max_mm = int(getattr(dcfg, "max_mm", 1600))
        cmin = int(getattr(dcfg, "closer_min_mm", 25))
        cmax = int(getattr(dcfg, "closer_max_mm", 220))
        min_area = int(getattr(dcfg, "min_area", 8))
        max_area = int(getattr(dcfg, "max_area", 380))

        valid = (plane >= min_mm) & (plane <= max_mm)
        if self._depth_bg is None or self._depth_bg.shape != plane.shape:
            self._depth_bg = plane.astype(np.float32)
            self._depth_warmup = 20
            return []
        if self._depth_warmup > 0:
            self._depth_bg = 0.7 * self._depth_bg + 0.3 * plane.astype(np.float32)
            self._depth_warmup -= 1
            return []

        bg = self._depth_bg
        cur = plane.astype(np.float32)
        closer = (bg - cur)
        fg = valid & (closer >= cmin) & (closer <= cmax)
        # Slow-learn background only on non-foreground (keep feeder/post)
        learn = ~fg
        if np.any(learn):
            bg[learn] = 0.96 * bg[learn] + 0.04 * cur[learn]
            # Fill in newly valid pixels
            newborn = learn & (bg <= 1) & valid
            bg[newborn] = cur[newborn]
        self._depth_bg = bg

        mask = fg.astype(np.uint8) * 255
        mask = cv2.medianBlur(mask, 3)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: list[Detection] = []
        sx = fw / float(dw)
        sy = fh / float(dh)
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            aspect = max(bw, bh) / max(1, min(bw, bh))
            if aspect > 2.4:
                continue
            x1 = x * sx
            y1 = y * sy
            x2 = (x + bw) * sx
            y2 = (y + bh) * sy
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            if not night and not self._point_in_feeder_rois(cx, cy, fw, fh):
                continue
            roi = plane[y : y + bh, x : x + bw]
            nz = roi[roi > 0]
            med = float(np.median(nz)) if nz.size else 0.0
            if med <= 0:
                continue
            self.last_depth_mm = med
            conf = min(0.72, 0.28 + area / 400.0 + (0.08 if 800 <= med <= 1400 else 0))
            dets.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    conf=conf,
                    label="feeder_depth",
                )
            )
        dets.sort(key=lambda d: d.conf, reverse=True)
        return dets[:3]

    def detect_birds_in(
        self, bgr: np.ndarray, *, conf_th: float | None = None
    ) -> list[Detection]:
        """YOLO birds on an arbitrary crop (close-up sip ROI). Serializes on the ONNX lock."""
        if self._session is None or bgr is None or getattr(bgr, "size", 0) == 0:
            return []
        try:
            return [
                d
                for d in self._detect_yolo(bgr, conf_th=conf_th)
                if d.label == "bird"
            ]
        except Exception:
            log.debug("detect_birds_in failed", exc_info=True)
            return []

    def _detect_yolo(self, bgr: np.ndarray, conf_th: float | None = None) -> list[Detection]:
        assert self._session and self._input_name
        thr = float(conf_th if conf_th is not None else self.cfg.confidence)
        ih, iw = self._input_shape
        img, ratio, pad = _letterbox(bgr, (ih, iw))
        blob = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, 0)
        with self._infer_lock:
            outs = self._session.run(None, {self._input_name: blob})
        return _parse_yolo(outs, ratio, pad, bgr.shape[:2], thr)

    def _feeder_zone_rects(
        self, w: int, h: int
    ) -> list[tuple[str, int, int, int, int]]:
        """Pixel rects (name, x0, y0, tw, th) from config zones."""
        rois = getattr(self.cfg, "feeder_rois", None)
        out: list[tuple[str, int, int, int, int]] = []
        if rois is None or not getattr(rois, "enabled", False):
            # Disabled → no ROI list (caller falls back to full-frame YOLO)
            return []
        else:
            zones = []
            for z in getattr(rois, "zones", []) or []:
                box = list(getattr(z, "box", None) or [])
                if len(box) < 4:
                    continue
                zones.append(
                    (
                        str(getattr(z, "name", "feeder")),
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                    )
                )
        for name, x, y, bw, bh in zones:
            x0 = int(max(0, min(w - 8, x * w)))
            y0 = int(max(0, min(h - 8, y * h)))
            tw = int(min(w - x0, max(64, bw * w)))
            th = int(min(h - y0, max(64, bh * h)))
            out.append((name, x0, y0, tw, th))
        return out

    def _point_in_feeder_rois(self, cx: float, cy: float, w: int, h: int) -> bool:
        for _name, x0, y0, tw, th in self._feeder_zone_rects(w, h):
            if x0 <= cx <= x0 + tw and y0 <= cy <= y0 + th:
                return True
        return False

    def _detect_yolo_feeders(self, bgr: np.ndarray) -> list[Detection]:
        """
        YOLO on dual feeder ROIs (enhanced per-crop) + rare full-frame pass.

        Avoids spending CPU on bright lawn/sky that drowns hummingbirds.
        """
        thr = float(self.cfg.confidence)
        tile_thr = max(0.18, thr - 0.06)
        h, w = bgr.shape[:2]
        dets: list[Detection] = []
        rois = getattr(self.cfg, "feeder_rois", None)
        min_side = int(getattr(rois, "min_input_side", 480) if rois else 480)
        full_every = int(getattr(rois, "full_frame_every", 8) if rois else 8)
        do_full = (self._frame_i % max(1, full_every)) == 0
        zone_rects = self._feeder_zone_rects(w, h)
        if not zone_rects:
            do_full = True

        try:
            from birdwatch.image_enhance import adaptive_enhance
        except Exception:
            adaptive_enhance = None  # type: ignore

        for _name, x0, y0, tw, th in zone_rects:
            crop = bgr[y0 : y0 + th, x0 : x0 + tw]
            if crop.size == 0:
                continue
            if adaptive_enhance is not None and getattr(self.cfg, "shade_enhance", True):
                try:
                    crop = adaptive_enhance(crop)
                except Exception:
                    pass
            ch, cw = crop.shape[:2]
            if max(ch, cw) < min_side:
                sc = float(min_side) / float(max(ch, cw))
                crop = cv2.resize(
                    crop,
                    (int(cw * sc), int(ch * sc)),
                    interpolation=cv2.INTER_CUBIC,
                )
                sx = sy = sc
            else:
                sx = sy = 1.0
            try:
                local = self._detect_yolo(crop, conf_th=tile_thr)
            except Exception:
                continue
            for d in local:
                if d.label != "bird":
                    continue
                dets.append(
                    Detection(
                        x1=d.x1 / sx + x0,
                        y1=d.y1 / sy + y0,
                        x2=d.x2 / sx + x0,
                        y2=d.y2 / sy + y0,
                        conf=d.conf,
                        label="bird",
                    )
                )

        # Occasional full-frame for birds outside ROIs (yard flyovers)
        if do_full:
            yolo_in = bgr
            if adaptive_enhance is not None and getattr(self.cfg, "shade_enhance", True):
                try:
                    yolo_in = adaptive_enhance(bgr)
                except Exception:
                    yolo_in = bgr
            try:
                full = self._detect_yolo(yolo_in, conf_th=thr)
                dets.extend([d for d in full if d.label == "bird"])
            except Exception:
                pass

        return _nms_birds(dets)

    def _detect_yolo_multiscale(self, bgr: np.ndarray) -> list[Detection]:
        """Back-compat alias → feeder ROI path."""
        return self._detect_yolo_feeders(bgr)


# Kinect v2 factory FOV — used to drop native 512x424 into color space
# without libfreenect2 Registration (GL pipeline cannot enable Depth).
_COLOR_HFOV = 84.1
_DEPTH_HFOV = 70.6
_COLOR_VFOV = 53.8
_DEPTH_VFOV = 60.0


def _approx_align_depth(native: np.ndarray, aw: int = 480, ah: int = 270) -> np.ndarray:
    """Nearest-neighbour FOV map of depth → color-shaped plane."""
    dh, dw = native.shape[:2]
    xs = (np.arange(aw, dtype=np.float32) + 0.5) / float(aw)
    ys = (np.arange(ah, dtype=np.float32) + 0.5) / float(ah)
    dx = (0.5 + (xs - 0.5) * (_COLOR_HFOV / _DEPTH_HFOV)) * dw
    dy = (0.5 + (ys - 0.5) * (_COLOR_VFOV / _DEPTH_VFOV)) * dh
    valid_x = (dx >= 0.0) & (dx < float(dw))
    valid_y = (dy >= 0.0) & (dy < float(dh))
    dxi = np.clip(dx.astype(np.int32), 0, dw - 1)
    dyi = np.clip(dy.astype(np.int32), 0, dh - 1)
    xx, yy = np.meshgrid(dxi, dyi)
    vx, vy = np.meshgrid(valid_x, valid_y)
    out = np.zeros((ah, aw), dtype=np.uint16)
    m = vx & vy
    out[m] = native[yy[m], xx[m]]
    return out


def _nms_birds(dets: list[Detection], iou_th: float = 0.45) -> list[Detection]:
    """Keep highest-conf bird boxes; pass motion through unchanged."""
    birds = [d for d in dets if d.label == "bird"]
    other = [d for d in dets if d.label != "bird"]
    birds.sort(key=lambda d: d.conf, reverse=True)
    keep: list[Detection] = []
    for d in birds:
        if any(_iou(d, k) >= iou_th for k in keep):
            continue
        keep.append(d)
    return keep + other


def _iou(a: Detection, b: Detection) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    ua = a.w * a.h + b.w * b.h - inter
    return float(inter / ua) if ua > 0 else 0.0


def _letterbox(
    im: np.ndarray, new_shape: tuple[int, int]
) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = im.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (new_shape[0] - nh) // 2
    left = (new_shape[1] - nw) // 2
    out = np.full((new_shape[0], new_shape[1], 3), 114, dtype=np.uint8)
    out[top : top + nh, left : left + nw] = resized
    return out, r, (left, top)


def _parse_yolo(
    outs: list,
    ratio: float,
    pad: tuple[float, float],
    orig_hw: tuple[int, int],
    conf_th: float,
) -> list[Detection]:
    """Support common YOLOv8 ONNX export shapes."""
    pred = outs[0]
    pred = np.squeeze(pred)
    if pred.ndim != 2:
        return []
    # (4+nc, n) or (n, 4+nc)
    if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 84:
        pred = pred.T
    dets: list[Detection] = []
    oh, ow = orig_hw
    pad_x, pad_y = pad
    for row in pred:
        if row.shape[0] < 6:
            continue
        # xywh + class scores
        scores = row[4:]
        cls_id = int(np.argmax(scores))
        conf = float(scores[cls_id])
        if conf < conf_th:
            continue
        # Prefer bird class; also allow high-conf person-less wildlife as generic
        label = "bird" if cls_id == COCO_BIRD else f"cls{cls_id}"
        if cls_id != COCO_BIRD and conf < max(conf_th, 0.55):
            continue
        if cls_id != COCO_BIRD:
            # skip non-birds for hummingbird station
            continue
        cx, cy, bw, bh = row[:4]
        x1 = (cx - bw / 2 - pad_x) / ratio
        y1 = (cy - bh / 2 - pad_y) / ratio
        x2 = (cx + bw / 2 - pad_x) / ratio
        y2 = (cy + bh / 2 - pad_y) / ratio
        x1 = float(np.clip(x1, 0, ow - 1))
        y1 = float(np.clip(y1, 0, oh - 1))
        x2 = float(np.clip(x2, 0, ow - 1))
        y2 = float(np.clip(y2, 0, oh - 1))
        # Allow very small boxes (hummingbird at range can be ~8–20 px)
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        dets.append(Detection(x1, y1, x2, y2, conf, label))
    dets.sort(key=lambda d: d.conf, reverse=True)
    return dets[:8]
