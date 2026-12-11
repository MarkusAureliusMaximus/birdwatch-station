#!/usr/bin/env python3
"""Create browser-friendly mono review MP4 + 16-bit mono WAV for existing clips."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import soundfile as sf  # noqa: E402

from birdwatch.media_web import make_review_mp4, write_web_wav  # noqa: E402

TS_RE = re.compile(r"(20\d{6}_\d{6})")


def main() -> None:
    clips = ROOT / "data" / "clips"
    audio_dir = clips / "audio"
    video_dir = clips / "video"
    n_wav = n_mux = 0

    if audio_dir.exists():
        for wav in sorted(audio_dir.glob("*.wav")):
            if wav.name.endswith("_web.wav"):
                continue
            web = wav.with_name(wav.stem + "_web.wav")
            if web.exists() and web.stat().st_mtime >= wav.stat().st_mtime:
                continue
            try:
                data, sr = sf.read(str(wav), dtype="float32")
                if write_web_wav(web, data, sr):
                    n_wav += 1
                    print("web wav", web.name)
            except Exception as e:
                print("skip wav", wav.name, e)

    if video_dir.exists() and audio_dir.exists():
        # Pair pure videos (not mux/av) with wavs by timestamp
        pure_videos = [
            p
            for p in video_dir.glob("*.mp4")
            if "_raw" not in p.name and "_av" not in p.name and not p.name.startswith("mux_")
        ]
        for vid in pure_videos:
            m = TS_RE.search(vid.name)
            if not m:
                continue
            ts = m.group(1)
            wavs = [
                p
                for p in audio_dir.glob(f"*{ts}*.wav")
                if not p.name.endswith("_web.wav")
            ]
            if not wavs:
                continue
            wav = wavs[0]
            out = video_dir / f"{vid.stem}_av.mp4"
            if out.exists() and out.stat().st_size > 50_000:
                # Rebuild if suspiciously large (old 1080p 4ch ~ multi-MB/sec)
                if out.stat().st_size < vid.stat().st_size * 1.5 and out.stat().st_mtime >= wav.stat().st_mtime:
                    continue
            # Force rebuild smaller phone-friendly review files
            if out.exists():
                try:
                    out.unlink()
                except Exception:
                    pass
            r = make_review_mp4(vid, wav, out, max_height=480, crf=26)
            if r:
                n_mux += 1
                print("review mux", r.name, f"{r.stat().st_size//1024}KB")

    print(f"done web_wav={n_wav} review_mux={n_mux}")


if __name__ == "__main__":
    main()
