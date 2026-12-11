# Architecture, efficiency, and “should we use Rust?”

## Current pipeline (shared memory — default)

```
Kinect v2 USB3
    │
    ▼
libfreenect2 (C++, OpenGL packet path)
    │  RGB 1920×1080 @ ~30 Hz hardware
    │  IR 512×424 (night; freenect2 needs Depth with IR)
    ▼
kinect_grabber (C++)
    │  memcpy RGBX → POSIX shm double-buffer  (/dev/shm/birdwatch_kinect_v2)
    │  NO JPEG on the hot path
    ▼
Python birdwatch
    │  mmap poll frame_seq → BGR view · async JPEG ring for clips only
    │  YOLO ONNX (throttled) + motion · audio · FastAPI
    ▼
LAN browser @ :8787  (snapshots ~4–10/s — not the capture rate)
```

## FPS after shared memory (measured on this OptiPlex)

| Path | Result |
|------|--------|
| Grabber → shm seq | ~27–30 Hz |
| Python full BGR convert | ~30 fps |
| **Full station status `video.fps`** | **~30 fps @ 1080p** |
| Old JPEG-to-disk path | ~15–20 fps |

Dashboard *looks* slower only because the browser refreshes snapshots a few times per second — capture/ring are full rate.

## Better than plain JPEG?

| Option | Speed | Quality | Complexity | Notes |
|--------|-------|---------|------------|--------|
| **stb JPEG** (old) | Slow | OK | Low | What we had first |
| **TurboJPEG / libjpeg-turbo** (now) | **Much faster** (SIMD) | Good | Low | Best drop-in on this box |
| **JPEG-XL / AVIF** | Often slower encode | Better | Medium | Wrong trade for live FPS |
| **PNG** | Slow / huge | Lossless | Low | Bad for 20+ fps |
| **MJPEG in shared memory / Unix socket** | Fast | Same | Medium | Avoids disk |
| **Raw RGBX shared memory** | Fastest | Full | Medium | Best path to solid 30 fps |
| **VAAPI / Quick Sync H.264** | Fast if wired | High | Higher | Better for *clips*, not live ring |

**Recommendation:** keep TurboJPEG for the drop-folder path; next big win is **shared memory frames** (no filesystem). Rust vs C++ is secondary to that design change.

## Kinect v2 hardware we can still use better

| Feature | Status | Use |
|---------|--------|-----|
| RGB 1080p30 | Active | Day vision + clips |
| IR | Supported in grabber (`--mode ir\|both`) | Night motion |
| Depth | Can enable with IR | Distance / size of visitor (future) |
| 4‑mic array 16 kHz (often PW→48 kHz) | Active | Blips + spectrograms |
| Registration (depth↔color align) | Not yet | Better auto-zoom scale |

## Would Rust help?

**Yes, a little — not a silver bullet.**

Rust (or better C++) wins on:

- Safer long-running grabber  
- Easy **shared-memory** ring without Python GIL  
- Multi-thread: capture / encode / write pipelines  

It does **not** magically make 1080p JPEG free. To beat ~20–24 fps you still need either:

1. Faster encode (TurboJPEG — done), or  
2. Less encode (720p live, 1080p stills), or  
3. No JPEG IPC (shared memory raw/MJPEG).

A sensible future path:

1. Keep Python for dashboard, BirdNET, YOLO, training UI  
2. Optional **Rust/C++ capture daemon** publishing frames via `memfd` / POSIX shm  
3. Python attaches as consumer  

Only rewrite capture + encode in Rust if we invest in shm; rewriting “everything” is high cost for low gain.

## Efficiency knobs already in the design

- JPEG ring in RAM (not raw BGR for 36 s — would be multi‑GB)  
- Vision every N frames + thermal throttle  
- Dashboard snapshot rate ≪ capture rate  
- Night = event clips only (no full-night video/audio dump)  
- Live preview downscaled; full res for event export  

## 720p / higher FPS later

After the feeder setup is stable, you can trade resolution for rate:

```yaml
buffers:
  video:
    width: 1280
    height: 720
    target_fps: 30
```

True **720p@60** needs the grabber to **downscale before encode** (Kinect still outputs 1080p). Easy follow-up if you want it.
