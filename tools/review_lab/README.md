# Birdwatch Review Lab

**Local desktop app** (Rust + egui) for reviewing all station captures, tagging, and building a training set.

- **No web server** — opens `data/catalog.db` and media files on disk only
- Browse **841+ events** (video, audio, A/V, stills, spectrograms, zoom galleries)
- **Play audio** in-app; **open video** in `mpv` / `ffplay` / `vlc`
- **Tag / care / ignore / species** → `data/training/annotations.json` (+ catalog species update)
- **Species totals** and **read-only SQL** for organization

## Build

```bash
source "$HOME/.cargo/env"
cd ~/birdwatch/tools/review_lab
cargo build --release
```

Binary: `target/release/birdwatch-review-lab`

## Run

```bash
# from anywhere
./target/release/birdwatch-review-lab --root /home/minicomp/birdwatch

# or with env
export BIRDWATCH_ROOT=/home/minicomp/birdwatch
./target/release/birdwatch-review-lab
```

Optional launcher:

```bash
ln -sf ~/birdwatch/tools/review_lab/target/release/birdwatch-review-lab \
  ~/.local/bin/birdwatch-review-lab
```

## Tips

| Action | How |
|--------|-----|
| Filter night video | Filters panel → Night only + Has video |
| Correct species | Detail pane → Species + Save annotation |
| Mark training care | Care / Ignore buttons → Save |
| Export training split | Training tab → write `export_split.json` |
| SQL explore | SQL tab (SELECT only) |
| Zoom stills | Auto-discovered as `*_zoom*.jpg` next to stills |

Video opens in an external player (install `mpv` if needed: `sudo apt install mpv`).

## Data files touched

| Path | Access |
|------|--------|
| `data/catalog.db` | read + species/label update |
| `data/training/annotations.json` | read/write |
| `data/clips/**` | read |
| `data/training/export_split.json` | write on export |

Does **not** start the station HTTP server or open network sockets for media.
