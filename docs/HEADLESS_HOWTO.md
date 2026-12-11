# Birdwatch Headless — How to Access & Use

Your station is designed to run **without a monitor**. Day-to-day you only need another PC on the same home Wi‑Fi/LAN.

---

## 1. Open the dashboards

On any phone/laptop/PC on your home network:

| Page | URL |
|------|-----|
| **Live + gallery** | http://10.0.0.85:8787/ |
| **Capture archive** (full history, retag, train) | http://10.0.0.85:8788/ |
| **Mic array** (waveform · spectrum · listen) | http://10.0.0.85:8787/audio |
| **Training lab** (tag clips) | http://10.0.0.85:8787/train |
| **API status** (JSON) | http://10.0.0.85:8787/api/status |
| **Events log** (JSON tail) | http://10.0.0.85:8787/api/events/log |
| **Health check** | http://10.0.0.85:8787/health |

### Review audio/video from another computer

1. Open **http://10.0.0.85:8787/** on any house PC
2. Hard-refresh once after updates: **Ctrl+Shift+R**
3. Click a **gallery card** → player opens with video/audio + spectrogram
4. Use **Download A/V / WAV / Video** buttons to save files locally
5. Media streams via `/api/file?path=…` with **byte-range** seeking (scrubbing works in Chrome/Firefox/Edge)
6. **Live mic listen**: open `/audio`, check **Listen**, raise **Gain** (default 8× + AGC). Browsers require a click to unlock audio.

Muxed clips are **H.264 + AAC** so they play natively in browsers.

> **IP may change** if the router reassigns DHCP. Find it from another machine:
>
> ```bash
> # From the station (if you SSH in)
> hostname -I
> # Or check your router's "connected devices" list for "minicomp" / OptiPlex
> ```
>
> Tip: reserve `10.0.0.85` (or whatever you use) as a **DHCP reservation** in the router so the address stays fixed.

Hard-refresh after updates: **Ctrl+Shift+R** (or Cmd+Shift+R on Mac).

---

## 2. What each page does

### Live dashboard (`/`)

- **Live view** — MJPEG stream (auto-fallback to JPEG poll); capture ~**30 fps** day RGB
- **Day/night** — light sensing + clock (HUD shows `L###` brightness)
- **boxes** — YOLO bird + motion overlays
- **zoom** — auto-crop on detection, or idle center crop
- **Gallery** — event clips (video, audio, spectrograms); click for full review player
- **Events log** — rolling list of recent detections (BirdNET species when available)
- **Bird ID** — BirdNET via birdnetlib when installed; else spectral_v2 heuristic
- **Clip 10s A/V** — manual dump of the ring buffers
- **Training lab** link — go tag clips

### Training lab (`/train`)

1. Pick a capture from the queue  
2. Mark **Care** (positive) or **Ignore** (noise / false positive)  
3. Optional species, tags, notes  
4. **Save** — stored in `~/birdwatch/data/training/annotations.json`  
5. **Export JSON** — download care/ignore sets for future local models  

---

## 3. Capture policy (what hits the disk)

| When | Audio | Video |
|------|--------|--------|
| **Day** | Bird-like blips only | Bird presence → clip |
| **Night** (default 20:00–06:00) | **All** sound blips only | **IR motion** clips only |
| **Never by default** | Full-night continuous WAV | Continuous video recording |

**Clips:** 5 seconds **before** the event + 25 seconds **after** (30 s total), from RAM rings.

Config: `~/birdwatch/config.yaml`

---

## 4. Start / stop / restart (headless)

### Desktop launcher (if you sit at the box once)

Double-click **Birdwatch Station** on the Desktop or applications menu.  
That runs `~/birdwatch/scripts/start_birdwatch.sh` and opens the local dashboard.

### Command line (SSH or local terminal)

```bash
# Start / restart
~/birdwatch/scripts/start_birdwatch.sh

# systemd user service
systemctl --user status birdwatch
systemctl --user restart birdwatch
systemctl --user stop birdwatch
systemctl --user start birdwatch

# Live logs
journalctl --user -u birdwatch -f
# or
tail -f ~/birdwatch/logs/stdout.log
```

### After a power cut

If **linger** is enabled (see §5), the service should come back by itself after boot + network.

If not:

1. SSH in, or plug a keyboard once  
2. Run `~/birdwatch/scripts/start_birdwatch.sh`  
   or `systemctl --user start birdwatch`

### Watchdog (auto-heal when “active but dead”)

systemd `Restart=on-failure` only helps when the process **exits**. Birdwatch often
stays running while camera/audio/HTTP freeze or RAM thrash. An external timer
checks health every **3 minutes** and hard-restarts if needed:

```bash
systemctl --user status birdwatch-watchdog.timer
tail -f ~/birdwatch/logs/watchdog.log
# manual check (no restart):
~/birdwatch/.venv/bin/python ~/birdwatch/scripts/birdwatch_watchdog.py --dry-run
```

**v2 policy (fewer false restarts):**
- **Hard** (restart after 1–2 ticks): service down, HTTP dead, audio/camera stalled, grabber missing, RSS ≳ 7.2 GB
- **Soft** (need **2 consecutive** ~6 min ticks): high memory 5.6–7 GB, night-but-color flash
- Skips night-stream check during light **probe** and dusk/dawn hour edges
- Cooldown **15 min**, max **3 restarts/hour**, **2.5 min** grace after start

Multi-viewer (2 phones/laptops): station sheds live encode rate, caps MJPEG to 3
streams, thins clip export (≤24 s visits, ≤48 frames @ 720p) so memory stays lower.

---

## 5. Start automatically on power-up

User service unit: `~/.config/systemd/user/birdwatch.service`

```bash
# Install / refresh unit + desktop launcher
bash ~/birdwatch/scripts/install_desktop_launcher.sh

# Enable start at login / boot (user service)
systemctl --user enable birdwatch
systemctl --user start birdwatch

# IMPORTANT for true headless boot (no one logs in on a screen):
# allow this user's services to run at boot
sudo loginctl enable-linger minicomp

# Confirm
loginctl show-user minicomp -p Linger
# should show: Linger=yes
systemctl --user is-enabled birdwatch
```

Without **linger**, user services only start after a graphical/login session. With linger, they start at boot — ideal for a feeder-side OptiPlex with no monitor.

---

## 6. SSH from another PC (optional)

```bash
ssh minicomp@10.0.0.85
cd ~/birdwatch
systemctl --user status birdwatch
```

(Enable SSH on the station if needed: `sudo apt install openssh-server`.)

---

## 7. Performance notes (this hardware)

| Mode | Resolution | Capture FPS | Notes |
|------|------------|-------------|--------|
| **Default (shm)** | 1920×1080 | **~30** | Shared memory; no JPEG on live path |
| Live browser view | 960-wide snapshot | ~3–4 refresh/s | Intentional — not lag of capture |
| Optional later | 1280×720 | headroom | Only if you want lower CPU |

Check real capture rate: open `/api/status` → `video.fps` and `video.mode` (`shm:color` is correct).

Shared memory file: `/dev/shm/birdwatch_kinect_v2` (~16 MB double-buffer).

---

## 8. Data layout on disk

```
~/birdwatch/
  config.yaml                 # all tunables
  data/live/frame.jpg         # latest frame (grabber → Python)
  data/clips/audio/           # blips + spectrograms
  data/clips/video/           # event videos
  data/clips/stills/          # stills / zoom
  data/detections/            # JSON metadata
  data/training/              # your Care/Ignore tags
  data/recordings/night/      # only if continuous_archive: true (off by default)
  logs/                       # stdout + birdwatch.log
  docs/HEADLESS_HOWTO.md      # this file
```

---

## 9. Security (home LAN)

- Bound to **0.0.0.0:8787** so any LAN device can open it  
- **Do not** port-forward 8787 to the public internet  
- For remote-from-away: use **Tailscale / WireGuard**, or a reverse proxy with HTTPS + auth  

---

## 10. Quick troubleshooting

| Symptom | Check |
|---------|--------|
| Page won’t load | `curl http://10.0.0.85:8787/health` · power · Wi‑Fi · IP changed? |
| No live image | `systemctl --user status birdwatch` · Kinect USB3 · `lsusb \| grep 045e` · `ls -la /dev/shm/birdwatch_kinect_v2` |
| Laggy live but fps~30 in status | Browser only snapshots; capture is fine — trust `video.fps` |
| mode is `jpeg_drop` not `shm` | Rebuild grabber: `bash ~/birdwatch/scripts/build_kinect_grabber.sh` · restart service |
| No boxes/zoom | Hard-refresh browser · confirm **boxes** / **zoom** checked |
| Hot / slow | `api/status` → `thermal_c` · close other apps · later try 720p |
| No audio blips | Night hours in config · RMS threshold · dashboard level meter |
| After reboot nothing runs | `loginctl show-user minicomp -p Linger` must be **yes** |

---

## 11. One-liner cheat sheet

```text
Dashboard:   http://10.0.0.85:8787/
Training:    http://10.0.0.85:8787/train
Restart:     systemctl --user restart birdwatch
Logs:        journalctl --user -u birdwatch -f
Config:      ~/birdwatch/config.yaml
This guide:  ~/birdwatch/docs/HEADLESS_HOWTO.md
```
