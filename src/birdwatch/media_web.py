"""Browser / phone friendly media: mono AAC+H264 review MP4 and 16-bit mono WAV."""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger(__name__)

TS_RE = re.compile(r"(20\d{6}_\d{6})")


def write_archive_wav(path: Path, samples: np.ndarray, sample_rate: int) -> bool:
    """Full-quality multi-channel archive WAV (PCM_32)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if samples.ndim == 1:
            samples = samples.reshape(-1, 1)
        sf.write(str(path), samples, sample_rate, subtype="PCM_32")
        return True
    except Exception:
        log.exception("archive wav write failed %s", path)
        return False


def _to_loud_mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        mono = samples.astype(np.float64)
    else:
        mono = samples.astype(np.float64).mean(axis=1)
    peak = float(np.max(np.abs(mono)) + 1e-12)
    gain = min(14.0, 0.92 / peak) if peak > 0 else 1.0
    return np.clip(mono * gain, -1.0, 1.0)


def write_web_wav(path: Path, samples: np.ndarray, sample_rate: int) -> Path | None:
    """
    Mono PCM_S16LE WAV — plays on Safari/Chrome/Firefox/iOS.
    32-bit multi-channel WAV is widely unsupported in mobile browsers.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        mono = _to_loud_mono(samples)
        sf.write(str(path), mono.astype(np.float32), sample_rate, subtype="PCM_16")
        # Also write mp3 for maximum HTML5 compatibility (phones love mp3)
        mp3 = path.with_suffix(".mp3")
        _ffmpeg_mp3(path, mp3)
        return path
    except Exception:
        log.exception("web wav write failed %s", path)
        return None


def _ffmpeg_mp3(wav_path: Path, mp3_path: Path) -> Path | None:
    """
    Wi‑Fi-friendly mono MP3: 48 kbps / 24 kHz keeps clips small (~30–50 KB)
    so phones can progressive-play without long buffer stalls on busy stations.
    """
    try:
        r = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(wav_path),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "48k",
                "-ac",
                "1",
                "-ar",
                "24000",
                "-compression_level",
                "7",
                str(mp3_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
        if r.returncode == 0 and mp3_path.is_file():
            return mp3_path
    except Exception:
        log.debug("mp3 encode failed for %s", wav_path)
    return None


def make_review_mp4(
    video: Path,
    audio: Path | None,
    out: Path,
    *,
    max_height: int = 480,
    crf: int = 26,
    audio_boost_db: float = 12.0,
) -> Path | None:
    """
    H.264 yuv420p + mono AAC + faststart — reliable on phone/desktop browsers.

    Defaults are Wi‑Fi friendly (480p, higher CRF) so clips start quickly.
    Outdoor Kinect audio is boosted so it is audible on phone speakers.
    """
    if not video.exists():
        return None
    out.parent.mkdir(parents=True, exist_ok=True)

    vf = f"scale=-2:min({max_height}\\,ih)"

    if audio and audio.exists():
        # One filter graph — ffmpeg rejects mixing -filter_complex with -vf
        graph = (
            f"[0:v]scale=-2:min({max_height}\\,ih)[v];"
            f"[1:a]volume={audio_boost_db}dB,aformat=sample_fmts=fltp:"
            f"sample_rates=48000:channel_layouts=mono[a]"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video),
            "-i",
            str(audio),
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-maxrate",
            "1200k",
            "-bufsize",
            "2400k",
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "baseline",  # max mobile compatibility
            "-level",
            "3.1",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-maxrate",
            "1200k",
            "-bufsize",
            "2400k",
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "baseline",
            "-level",
            "3.1",
            "-vf",
            vf,
            "-movflags",
            "+faststart",
            str(out),
        ]

    try:
        r = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=180,
            check=False,
        )
        if r.returncode == 0 and out.exists() and out.stat().st_size > 1000:
            return out
        err = (r.stderr or b"").decode("utf-8", errors="replace")[-500:]
        log.warning("review mp4 failed rc=%s: %s", r.returncode, err)
    except Exception:
        log.exception("review mp4 exception")
    return None


def ensure_review_bundle(
    root: Path,
    *,
    video_rel: str | None = None,
    audio_rel: str | None = None,
) -> dict[str, str | None]:
    """
    Ensure browser-safe review files exist for a clip pair.
    Returns relative paths under project root (data/...).
    """
    out: dict[str, str | None] = {
        "av_mux": None,
        "wav_web": None,
        "mp3": None,
        "video": video_rel,
        "wav": audio_rel,
    }

    def abs_from_rel(rel: str | None) -> Path | None:
        if not rel:
            return None
        rel = rel.replace("\\", "/").lstrip("/")
        if rel.startswith("data/"):
            p = root / rel
        else:
            p = root / "data" / rel
        return p if p.is_file() else None

    vpath = abs_from_rel(video_rel)
    apath = abs_from_rel(audio_rel)

    # Infer missing half by timestamp
    ts = None
    for rel in (video_rel, audio_rel):
        if not rel:
            continue
        m = TS_RE.search(rel)
        if m:
            ts = m.group(1)
            break

    if ts and not vpath:
        vdir = root / "data" / "clips" / "video"
        cands = sorted(vdir.glob(f"*{ts}*.mp4")) if vdir.is_dir() else []
        cands = [
            p
            for p in cands
            if "_av" not in p.name and "mux_" not in p.name and "_raw" not in p.name
        ]
        if cands:
            vpath = cands[0]
            out["video"] = "data/" + str(vpath.relative_to(root / "data")).replace(
                "\\", "/"
            )
            # fix: relative to root
            try:
                out["video"] = str(vpath.relative_to(root)).replace("\\", "/")
            except Exception:
                out["video"] = f"data/clips/video/{vpath.name}"

    if ts and not apath:
        adir = root / "data" / "clips" / "audio"
        cands = (
            [
                p
                for p in adir.glob(f"*{ts}*.wav")
                if not p.name.endswith("_web.wav")
            ]
            if adir.is_dir()
            else []
        )
        if cands:
            apath = cands[0]
            try:
                out["wav"] = str(apath.relative_to(root)).replace("\\", "/")
            except Exception:
                out["wav"] = f"data/clips/audio/{apath.name}"

    # web wav
    if apath and apath.is_file():
        web = apath.with_name(apath.stem + "_web.wav")
        if not web.is_file() or web.stat().st_mtime < apath.stat().st_mtime:
            try:
                data, sr = sf.read(str(apath), dtype="float32")
                write_web_wav(web, data, sr)
            except Exception:
                log.exception("ensure web wav failed")
        if web.is_file():
            try:
                out["wav_web"] = str(web.relative_to(root)).replace("\\", "/")
            except Exception:
                out["wav_web"] = f"data/clips/audio/{web.name}"
            # mp3 next to web wav: foo_web.wav → foo_web.mp3
            mp3 = web.with_suffix(".mp3")
            if not mp3.is_file() or mp3.stat().st_mtime < web.stat().st_mtime:
                _ffmpeg_mp3(web, mp3)
            if mp3.is_file():
                try:
                    out["mp3"] = str(mp3.relative_to(root)).replace("\\", "/")
                except Exception:
                    out["mp3"] = f"data/clips/audio/{mp3.name}"

    # review mux (always prefer regenerating if missing/tiny)
    if vpath and vpath.is_file():
        av = vpath.with_name(vpath.stem + "_av.mp4")
        need = (not av.is_file()) or av.stat().st_size < 5000
        if apath and apath.is_file() and av.is_file():
            # Rebuild if sources newer
            if av.stat().st_mtime < max(vpath.stat().st_mtime, apath.stat().st_mtime):
                need = True
        if need:
            make_review_mp4(vpath, apath if apath and apath.is_file() else None, av)
        if av.is_file():
            try:
                out["av_mux"] = str(av.relative_to(root)).replace("\\", "/")
            except Exception:
                out["av_mux"] = f"data/clips/video/{av.name}"

    return out


def mux_archive_av(video: Path, audio: Path, out: Path) -> Path | None:
    """Browser review mux (used by station)."""
    return make_review_mp4(video, audio, out, max_height=480, crf=26)
