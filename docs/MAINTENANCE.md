# Library, species names & nightly maintain

## Canonical species names

`birdwatch.species_names` maps scientific binomials → English common names so
the same bird is not split across folders:

| Before | After |
|--------|--------|
| `Sitta_canadensis/` + `Red-breasted_Nuthatch/` | **`Red-breasted_Nuthatch/`** only |
| `Cyanocitta_stelleri/` + `Steller_s_Jay/` | **`Steller's_Jay/`** |

New events get canonical names via `catalog.primary_species()`.

## Library layout (after rebuild)

```
data/library/
  by_species/<Common>/     # birds only (legacy browse path)
  birds/<Common>/          # same bird media
  nonbirds/<kind>/         # human / mechanical / mammal
  motion/                  # night IR / motion-only
  review/<label>/          # spectral / heuristic / uncertain
  by_date/<YYYY-MM-DD>/{birds,nonbirds,motion,review}/...
```

Clips under `data/clips/` are never moved — only symlinks.

## Scripts

| Script | Purpose |
|--------|---------|
| `scripts/backfill_seen.py` | Set `seen_on_camera` on historical vision clips |
| `scripts/backfill_shelf.py` | Re-classify non-birds → shelf |
| `scripts/rebuild_library.py` | Wipe + rebuild library with canonical names |
| `scripts/nightly_maintain.py` | All of the above + broken links + vacuum + report |
| `scripts/backfill_catalog.py` | Reindex SQLite from detections |

### Run once (recommended after upgrade)

```bash
cd ~/birdwatch
.venv/bin/python scripts/backfill_seen.py
.venv/bin/python scripts/backfill_shelf.py
.venv/bin/python scripts/rebuild_library.py
# or all-in-one:
.venv/bin/python scripts/nightly_maintain.py
```

### Nightly timer

```bash
cp scripts/birdwatch-maintain.service scripts/birdwatch-maintain.timer \
  ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now birdwatch-maintain.timer
systemctl --user list-timers | grep birdwatch
```

Reports land in `data/reports/maintain_YYYY-MM-DD.{json,md}`.

## Seen tab

- Live: YOLO / night IR motion sets `seen_on_camera` + trigger.
- Historical: `backfill_seen.py` + station gallery load infers vision labels.
- Filter: **Seen** chip on the live dashboard (`:8787`).
