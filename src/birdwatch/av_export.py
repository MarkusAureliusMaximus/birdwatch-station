"""Synchronized audio + video export from ring buffers."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from birdwatch.config import Settings
from birdwatch.media_web import make_review_mp4, write_archive_wav, write_web_wav
from birdwatch.spectrogram import save_spectrogram
from birdwatch.video_clips import export_clip

log = logging.getLogger(__name__)


def export_synced_event(
    settings: Settings,
    *,
    frames: list[tuple[float, np.ndarray]],
    audio: np.ndarray,
    audio_sr: int,
    start_t: float,
    end_t: float,
    label: str,
    trigger: str,
    peak_rms: float = 0.0,
    bird_hits: list[dict] | None = None,
    zoom_frames: list[np.ndarray] | None = None,
    conf: float = 0.0,
    save_spectrogram_flag: bool = True,
    n_fft: int = 4096,
    hop: int = 512,
    write_video: bool = True,
) -> dict[str, Any] | None:
    """
    Write archive WAV + review WAV + video MP4 + browser A/V mux + spectrogram.
    """
    if audio.size == 0 and not frames:
        return None

    ts = datetime.fromtimestamp(start_t).strftime("%Y%m%d_%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:60]
    audio_dir = settings.abs(settings.paths.clips) / "audio"
    video_dir = settings.abs(settings.paths.clips) / "video"
    still_dir = settings.abs(settings.paths.clips) / "stills"
    for d in (audio_dir, video_dir, still_dir):
        d.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {
        "type": "av_event" if (audio.size and frames) else (
            "audio_event" if audio.size else "video_clip"
        ),
        "label": label,
        "trigger": trigger,
        "start_t": start_t,
        "end_t": end_t,
        "duration_sec": max(0.0, end_t - start_t),
        "peak_rms": peak_rms,
        "confidence": conf,
        "bird_hits": bird_hits or [],
        "created": datetime.now().isoformat(timespec="seconds"),
        "wav": None,
        "wav_web": None,
        "spectrogram": None,
        "video": None,
        "av_mux": None,
        "still": None,
        "zoom": None,
    }

    # --- audio ---
    if audio.size:
        if audio.ndim == 1:
            audio = audio.reshape(-1, 1)
        wav_path = audio_dir / f"{safe}_{ts}.wav"
        web_path = audio_dir / f"{safe}_{ts}_web.wav"
        if write_archive_wav(wav_path, audio, audio_sr):
            meta["wav"] = str(wav_path.relative_to(settings.root))
            meta["channels"] = int(audio.shape[1])
            meta["sample_rate"] = audio_sr
            meta["duration_sec"] = audio.shape[0] / audio_sr
        web = write_web_wav(web_path, audio, audio_sr)
        if web:
            meta["wav_web"] = str(web.relative_to(settings.root))

        if save_spectrogram_flag and meta["wav"]:
            spec_path = audio_dir / f"{safe}_{ts}_spec.png"
            try:
                mono = audio.astype(np.float64).mean(axis=1)
                na = settings.night_audio
                save_spectrogram(
                    mono,
                    audio_sr,
                    spec_path,
                    n_fft=getattr(na, "spectrogram_n_fft", n_fft),
                    hop=getattr(na, "spectrogram_hop", hop),
                    fmin=getattr(na, "spec_fmin", 100.0),
                    fmax=getattr(na, "spec_fmax", None),
                    noise_percentile=getattr(na, "spec_noise_percentile", 18.0),
                    signal_percentile=getattr(na, "spec_signal_percentile", 99.6),
                    floor_margin_db=getattr(na, "spec_floor_margin_db", 5.0),
                    highpass_hz=getattr(na, "spec_highpass_hz", 120.0),
                    title=f"{label} · rms {peak_rms:.4f}",
                    dpi=int(getattr(na, "spectrogram_dpi", 200) or 200),
                    dual_panel=bool(getattr(na, "spec_dual_panel", True)),
                    bird_fmin=float(getattr(na, "spec_bird_fmin", 1200.0)),
                    bird_fmax=float(getattr(na, "spec_bird_fmax", 14000.0)),
                )
                meta["spectrogram"] = str(spec_path.relative_to(settings.root))
            except Exception:
                log.exception("spectrogram failed")

    # --- video / stills ---
    if frames:
        vmeta = export_clip(
            settings,
            frames,
            label=safe,
            zoom_frames=zoom_frames,
            meta_extra={
                "trigger": trigger,
                "confidence": conf,
                "bird_hits": bird_hits or [],
            },
            write_video=write_video and len(frames) >= 3,
        )
        if vmeta:
            meta["video"] = vmeta.get("video")
            meta["still"] = vmeta.get("still")
            meta["zoom"] = vmeta.get("zoom")
            if vmeta.get("zoom_video"):
                meta["zoom_video"] = vmeta.get("zoom_video")
            if vmeta.get("zoom_gallery"):
                meta["zoom_gallery"] = vmeta.get("zoom_gallery")
            meta["fps"] = vmeta.get("fps")
            meta["frames"] = vmeta.get("frames")
            meta["width"] = vmeta.get("width")
            meta["height"] = vmeta.get("height")
            if meta.get("wav") and meta.get("video"):
                meta["type"] = "av_event"
            elif meta.get("video"):
                meta["type"] = "video_clip"
            elif meta.get("wav"):
                meta["type"] = "audio_event"

    # --- browser A/V (mono AAC + H.264 + faststart) ---
    # Skip second ffmpeg mux when RSS already high — still/mp4 alone keeps dashboard usable
    if meta.get("video"):
        skip_mux = False
        try:
            with open("/proc/self/status", encoding="utf-8") as _f:
                for _line in _f:
                    if _line.startswith("VmRSS:"):
                        if float(_line.split()[1]) / 1024.0 >= 3200:
                            skip_mux = True
                        break
        except Exception:
            skip_mux = False
        if not skip_mux:
            vpath = settings.root / meta["video"]
            apath = settings.root / meta["wav"] if meta.get("wav") else None
            mux_out = video_dir / f"{safe}_{ts}_av.mp4"
            mux = make_review_mp4(vpath, apath, mux_out, max_height=480, crf=26)
            if mux:
                meta["av_mux"] = str(mux.relative_to(settings.root))
                meta["type"] = "av_event" if meta.get("wav") else meta["type"]
        elif meta.get("wav"):
            meta["type"] = "av_event"
            meta["av_mux_skipped"] = "memory"

    det_dir = settings.abs(settings.paths.detections) / (
        "av" if meta["type"] == "av_event" else (
            "audio" if meta["type"] == "audio_event" else "video"
        )
    )
    det_dir.mkdir(parents=True, exist_ok=True)
    with open(det_dir / f"{safe}_{ts}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    log.info(
        "Synced event %s type=%s wav=%s video=%s mux=%s hits=%s",
        label,
        meta["type"],
        bool(meta.get("wav")),
        bool(meta.get("video")),
        bool(meta.get("av_mux")),
        len(bird_hits or []),
    )
    return meta


def _mux_av(video: Path, audio: Path, out: Path) -> Path | None:
    """Back-compat wrapper used by station.manual paths."""
    return make_review_mp4(video, audio, out, max_height=720, crf=22)
