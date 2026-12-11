# Capture Archive & Training Lab

**Separate service** from the live dashboard so heavy review never fights the 24/7 station for RAM/CPU.

| Service | Port | Role |
|---------|------|------|
| Live station | **8787** | Kinect, mics, detection, lite gallery |
| Archive lab | **8788** | All historical captures, retag, train export |

## Open

On this machine or any LAN device:

```
http://<station-ip>:8788/
```

Local only: `http://127.0.0.1:8788/`

## Features

- **By name** — left rail groups every species / label bucket with counts  
- **Full history** — paginated from `catalog.db` (not the live 500-tile gallery)  
- **Filters** — day, kind (bird/human/mechanical/…), video-only, night  
- **Player** — audio / video / spectrogram / still  
- **Correct tags** — species, scientific name, kind, freeform tags, notes  
- **Care / Ignore** — positive vs negative training labels  
- **Export training** — JSON under `data/training/exports/`  
- **Run local dataset** — builds `data/training/datasets/positive_*.jsonl` + `negative_*.jsonl` + manifest  

Live models stay stock until you fine-tune offline with those JSONL files.

## Systemd

```bash
systemctl --user status birdwatch-archive
systemctl --user restart birdwatch-archive
# enable on login:
systemctl --user enable birdwatch-archive
```

Unit: `scripts/birdwatch-archive.service` → `~/.config/systemd/user/`

## CLI

```bash
cd ~/birdwatch
.venv/bin/birdwatch-archive --host 0.0.0.0 --port 8788
# or
.venv/bin/birdwatch --archive --port 8788
```

## Data written by archive

| Path | Purpose |
|------|---------|
| `data/training/annotations.json` | Care/ignore + tags |
| `data/training/corrections/*.json` | Per-event correction sidecars |
| `data/training/exports/` | Full export snapshots |
| `data/training/datasets/` | JSONL train sets + manifests |
| `data/catalog.db` | Species/label updates |

Does **not** move or delete clips under `data/clips/`.
