# Birdwatch Station

24/7 **hummingbird watcher** + **night bioacoustics** recorder for a Kinect v2 on a small x86 box (Dell OptiPlex / similar).

## Design priorities

1. **Quality & frame rate** — Kinect RGB at full 1920×1080 when capturing; clips use high-CRF H.264.
2. **Always-on ring buffers** — clip *after* the event with pre/post roll (audio + video).
3. **CPU / thermal safety** — vision throttles by temp and inference time; dashboard uses snapshots (~4 Hz), not a raw 30 fps MJPEG firehose.
4. **Headless LAN dashboard** — no monitor required on the station; browse from any house PC at `http://<station-ip>:8787/`.
5. **Day / night audio policy** — night keeps **all** blips; day keeps **bird** blips only; vision events always try to attach audio.

## Hardware (this machine)

| Item | Notes |
|------|--------|
| CPU | Intel i5-8400T (6c) — keep vision budget modest |
| RAM | ~14 GB |
| GPU | Intel UHD 630 (no CUDA) — ONNX Runtime CPU |
| Sensor | Xbox Kinect v2 (`045e:02c4`) USB3 |
| Audio | Kinect 4-mic array @ 16 kHz S32_LE (`hw:1,0`) |

## Headless access (day to day)

**Full guide:** [`docs/HEADLESS_HOWTO.md`](docs/HEADLESS_HOWTO.md)  
**Architecture / FPS / Rust notes:** [`docs/ARCHITECTURE_AND_EFFICIENCY.md`](docs/ARCHITECTURE_AND_EFFICIENCY.md)

| | |
|--|--|
| Live dashboard | http://10.0.0.85:8787/ |
| Training lab | http://10.0.0.85:8787/train |
| Restart | `systemctl --user restart birdwatch` |
| Boot start | service **enabled** + `Linger=yes` for user `minicomp` |

## Quick start

```bash
export PATH="$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.local/lib:${LD_LIBRARY_PATH:-}"

cd ~/birdwatch
uv sync

# Optional: bird class detector (motion works without it)
uv run python scripts/download_models.py

# Kinect grabber (libfreenect2 + TurboJPEG)
bash scripts/build_kinect_grabber.sh

# Run station + dashboard (LAN)
uv run birdwatch
# → http://<this-host>:8787/
```

Audio-only (coolest CPU):

```bash
uv run birdwatch --audio-only
```

Localhost-only bind:

```bash
uv run birdwatch --host 127.0.0.1
```

## Dashboard (from another PC)

On any browser on your home LAN:

```text
http://10.0.0.85:8787/
```

(Use the station’s current IP if DHCP changed.)

- **Live view** — annotated JPEG snapshot (~3–4/s) — not a 30 fps stream.
- **Auto-zoom** — ROI crop around bird/motion with EMA smoothing.
- **Gallery filters** — All / A/V / Birds / Audio / Video / Night.
- **Spectrograms** — noise-floor subtracted (blips on dark background, not orange sea).
- **Clip 10s A/V** — dump the ring buffer(s) on demand.
- **Day badge / night badge** — live policy indicator + level meter.

### Capture policy

| When | Audio | Video |
|------|--------|--------|
| **Day** | Blips kept only if bird-like (BirdNET or spectral heuristic) | YOLO bird presence → clip |
| **Night** (20:00–06:00 default) | **All** blips + 15‑min archives | Same when light allows |
| **Either** | Pre/post roll from 120s audio ring | Synced frames from video ring when possible |

### Spectrograms

Tuned for quiet Kinect mics:

- high-pass ~150 Hz  
- per-frequency noise floor subtraction  
- display clipped to percentiles so real events **pop**  
- band focused ~200–8000 Hz  

Adjust in `config.yaml` under `night_audio.spec_*`.

## Features

| Feature | Behavior |
|---------|----------|
| Audio ring | ~120 s multi-channel PCM in RAM |
| Night archive | 15 min WAV chunks while “night” hours |
| Sound events | RMS threshold → pre/post roll clip + spectrogram |
| Video ring | ~30 s RGB frames @ target FPS |
| Presence | Motion and/or YOLOv8n bird class |
| Auto-zoom | Margin crop, EMA-smoothed, still + clip |
| Thermal | Slows vision loop if CPU package > ~75–85 °C |

Config: `config.yaml`.

## Security (home LAN vs outbound)

**Default is internal.** The app sets basic hardening headers and mounts media for the household LAN.

For **outbound / remote** access, do **not** port-forward 8787 raw. Prefer:

1. **Tailscale / WireGuard** (best) — private mesh, no public ports.
2. **Reverse proxy** (Caddy/Nginx) with **HTTPS + auth** (basic auth or OAuth).
3. Bind dashboard to `127.0.0.1` and only expose via the tunnel.

Never put an unauthenticated capture gallery on the open internet.

## Layout

```
birdwatch/
  config.yaml
  src/birdwatch/     # station, audio, vision, web
  data/live/         # kinect_grabber → frame.jpg
  data/clips/        # audio + video bites
  data/detections/   # JSON metadata
  data/recordings/night/
  models/            # yolov8n.onnx
  scripts/           # grabber build, model download
```

## Kinect stack

- `libfreenect2` installed under `~/.local` (OpenGL pipeline).
- udev rules: `/etc/udev/rules.d/90-kinect2.rules`
- Grabber: `~/.local/bin/kinect_grabber` writes `data/live/frame.jpg` at target FPS.

If the grabber is missing, the station falls back to a **test pattern** so the dashboard still works while you fix USB/drivers.

## systemd (optional 24/7)

```ini
# ~/.config/systemd/user/birdwatch.service
[Unit]
Description=Birdwatch station
After=network.target sound.target

[Service]
Type=simple
WorkingDirectory=%h/birdwatch
Environment=PATH=%h/.local/bin:/usr/bin
Environment=LD_LIBRARY_PATH=%h/.local/lib
ExecStart=%h/birdwatch/.venv/bin/birdwatch --host 0.0.0.0 --port 8787
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now birdwatch
```
