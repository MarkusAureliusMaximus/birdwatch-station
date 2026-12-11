"""Export video clips from the frame ring buffer (full quality when possible)."""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from birdwatch.config import Settings

log = logging.getLogger(__name__)


def export_clip(
    settings: Settings,
    frames: list[tuple[float, np.ndarray]],
    label: str = "bird",
    zoom_frames: list[np.ndarray] | None = None,
    meta_extra: dict | None = None,
    write_video: bool = True,
) -> dict | None:
    if not frames:
        return None
    start_t = frames[0][0]
    end_t = frames[-1][0]
    ts = datetime.fromtimestamp(start_t).strftime("%Y%m%d_%H%M%S")
    out_dir = settings.abs(settings.paths.clips) / "video"
    still_dir = settings.abs(settings.paths.clips) / "stills"
    out_dir.mkdir(parents=True, exist_ok=True)
    still_dir.mkdir(parents=True, exist_ok=True)

    # Infer FPS from timestamps
    if len(frames) >= 2:
        dts = np.diff([t for t, _ in frames])
        med = float(np.median(dts[dts > 0])) if np.any(dts > 0) else 1 / 30
        fps = max(5.0, min(60.0, 1.0 / med))
    else:
        fps = float(settings.buffers.video.target_fps)

    n_frames = len(frames)
    mid_idx = n_frames // 2
    mid = frames[mid_idx][1].copy()
    h, w = mid.shape[:2]
    video_path = None
    fourcc = cv2.VideoWriter_fourcc(*settings.vision.clip.codec)
    do_video = bool(write_video) and n_frames >= 3
    if do_video:
        raw_path = out_dir / f"{label}_{ts}_raw.mp4"
        final_path = out_dir / f"{label}_{ts}.mp4"

        writer = cv2.VideoWriter(str(raw_path), fourcc, fps, (w, h))
        if not writer.isOpened():
            log.error("VideoWriter failed for %s", raw_path)
        else:
            # Stream-write then drop frame refs so peak RAM falls as we encode
            for i, (_, fr) in enumerate(frames):
                if fr is None:
                    continue
                if fr.shape[0] != h or fr.shape[1] != w:
                    fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
                writer.write(fr)
                frames[i] = (frames[i][0], None)  # type: ignore[index]
            writer.release()
            remuxed = _ffmpeg_h264(raw_path, final_path)
            if remuxed:
                try:
                    raw_path.unlink(missing_ok=True)
                except Exception:
                    pass
                video_path = final_path
            else:
                video_path = raw_path
    else:
        log.info("Stills-only export %s (%d frames)", label, n_frames)
    frames.clear()

    clip_cfg = getattr(settings.vision, "clip", None)
    still_q = int(getattr(clip_cfg, "still_jpeg_quality", 95) or 95)
    zoom_q = int(getattr(clip_cfg, "zoom_jpeg_quality", 98) or 98)
    export_side = int(
        getattr(getattr(settings.vision, "auto_zoom", None), "export_side", 960)
        or 960
    )
    export_side = max(640, min(export_side, 1280))

    # Full still: outdoor balance + portrait path for sun/overcast
    try:
        from birdwatch.image_enhance import enhance_zoom_portrait

        mid_out = enhance_zoom_portrait(mid)
    except Exception:
        try:
            from birdwatch.image_enhance import adaptive_enhance

            mid_out = adaptive_enhance(mid)
        except Exception:
            mid_out = mid
    still_path = still_dir / f"{label}_{ts}.jpg"
    cv2.imwrite(
        str(still_path),
        mid_out,
        [int(cv2.IMWRITE_JPEG_QUALITY), still_q],
    )
    del mid, mid_out

    zoom_path = None
    zoom_video_path = None
    zoom_gallery: list[str] = []
    if zoom_frames:
        # Cap candidates — long visits used to hand us 90 full BGR zooms
        zlist = [z for z in zoom_frames if z is not None and getattr(z, "size", 0)]
        n_gallery = int(getattr(clip_cfg, "zoom_gallery_count", 4) or 4)
        n_gallery = max(1, min(6, n_gallery))
        # Uniform subsample before expensive portrait enhance
        max_score = max(n_gallery * 2, 8)
        if len(zlist) > max_score:
            step = len(zlist) / float(max_score)
            zlist = [zlist[int(i * step)] for i in range(max_score)]

        # Prefer native-res crops (export harvest) over compact live HUD copies
        def _native_score(z: np.ndarray) -> float:
            g = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY) if z.ndim == 3 else z
            sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
            px = float(max(z.shape[:2]))
            # Reward both sharpness and native pixel count so 360px HUD
            # copies lose to a 200px native crop that we will Lanczos.
            return sharp * (1.0 + min(px, 960.0) / 480.0)

        scored_raw: list[tuple[float, np.ndarray]] = []
        for z in zlist:
            scored_raw.append((_native_score(z), z))
        scored_raw.sort(key=lambda x: -x[0])

        scored: list[tuple[float, np.ndarray]] = []
        for sc, z in scored_raw[:n_gallery]:
            try:
                from birdwatch.image_enhance import enhance_hummingbird_portrait

                z_out = enhance_hummingbird_portrait(z, target_side=export_side)
            except Exception:
                try:
                    from birdwatch.image_enhance import enhance_zoom_portrait

                    z_out = enhance_zoom_portrait(z)
                except Exception:
                    z_out = z
            scored.append((sc, z_out))

        if scored:
            best_z = scored[0][1]
            zoom_path = still_dir / f"{label}_{ts}_zoom.jpg"
            cv2.imwrite(
                str(zoom_path), best_z, [int(cv2.IMWRITE_JPEG_QUALITY), zoom_q]
            )
            for i, (_sc, zimg) in enumerate(scored[:n_gallery]):
                if i == 0:
                    zoom_gallery.append(str(zoom_path.relative_to(settings.root)))
                    continue
                p = still_dir / f"{label}_{ts}_zoom_{i:02d}.jpg"
                cv2.imwrite(
                    str(p), zimg, [int(cv2.IMWRITE_JPEG_QUALITY), max(94, zoom_q - 2)]
                )
                zoom_gallery.append(str(p.relative_to(settings.root)))
            log.info(
                "Zoom gallery %s: %d stills (best sharp=%.0f, %dx%d)",
                label,
                len(zoom_gallery),
                scored[0][0],
                best_z.shape[1],
                best_z.shape[0],
            )

        # Short zoom video from a sparse subset (keep thin for multi-viewer hosts)
        zvid = zlist[:: max(1, len(zlist) // 12)][:12] if zlist else []
        if len(zvid) >= 4:
            zh = max(z.shape[0] for z in zvid)
            zw = max(z.shape[1] for z in zvid)
            zfps = min(fps, 16.0)
            zraw = out_dir / f"{label}_{ts}_zoom_raw.mp4"
            zfinal = out_dir / f"{label}_{ts}_zoom.mp4"
            zwriter = cv2.VideoWriter(str(zraw), fourcc, zfps, (zw, zh))
            if zwriter.isOpened():
                for z in zvid:
                    if z is None or z.size == 0:
                        continue
                    if z.shape[0] != zh or z.shape[1] != zw:
                        z = cv2.resize(z, (zw, zh), interpolation=cv2.INTER_AREA)
                    zwriter.write(z)
                zwriter.release()
                if _ffmpeg_h264(zraw, zfinal):
                    try:
                        zraw.unlink(missing_ok=True)
                    except Exception:
                        pass
                    zoom_video_path = zfinal
                elif zraw.is_file():
                    zoom_video_path = zraw
        del zlist, scored_raw, scored

    meta = {
        "type": "video_clip" if video_path else "still",
        "label": label,
        "video": (
            str(video_path.relative_to(settings.root)) if video_path else None
        ),
        "still": str(still_path.relative_to(settings.root)),
        "zoom": str(zoom_path.relative_to(settings.root)) if zoom_path else None,
        "zoom_gallery": zoom_gallery or None,
        "zoom_video": (
            str(zoom_video_path.relative_to(settings.root)) if zoom_video_path else None
        ),
        "start_t": start_t,
        "end_t": end_t,
        "duration_sec": end_t - start_t,
        "fps": fps,
        "frames": n_frames,
        "width": w,
        "height": h,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    if meta_extra:
        meta.update(meta_extra)
    det_dir = settings.abs(settings.paths.detections) / "video"
    det_dir.mkdir(parents=True, exist_ok=True)
    with open(det_dir / f"{label}_{ts}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log.info(
        "Video clip %s (%s frames @ %.1ffps, %.1fs)",
        video_path.name if video_path else f"{label}_{ts} (stills)",
        meta["frames"],
        fps,
        meta["duration_sec"],
    )
    return meta


def _ffmpeg_h264(src: Path, dst: Path) -> bool:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",  # CPU-friendly; good quality for wildlife
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "main",  # widest phone/browser support
        "-level",
        "4.0",
        "-movflags",
        "+faststart",  # moov atom first — critical for Wi‑Fi progressive play
        str(dst),
    ]
    try:
        r = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=120,
        )
        return r.returncode == 0 and dst.exists()
    except Exception:
        return False
