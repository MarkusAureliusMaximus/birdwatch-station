#!/usr/bin/env python3
"""Generate missing full-scale spectrograms and catalog them.

Priority: hummingbirds, then named birds. Skips mechanical/unknown hiss.

  cd ~/birdwatch
  .venv/bin/python scripts/backfill_spectrograms.py --hummingbirds
  .venv/bin/python scripts/backfill_spectrograms.py --named --limit 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from birdwatch.catalog import Catalog  # noqa: E402
from birdwatch.config import load_settings  # noqa: E402
from birdwatch.spectrogram import save_spectrogram_from_wav  # noqa: E402


_SKIP = (
    "mechanical",
    "high-pitch",
    "spectral-only",
    "bird-like",
    "bird-call",
    "unknown sound",
    "sighting",
    "motion",
    "feeder sip",
)


def _want(species: str, label: str, *, hummingbirds: bool, named: bool) -> bool:
    blob = f"{species} {label}".lower()
    if hummingbirds and "humming" in blob:
        return True
    if not named:
        return False
    if any(s in blob for s in _SKIP):
        return False
    sp = (species or "").strip()
    if not sp or sp.lower() in _SKIP:
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=250)
    ap.add_argument("--hummingbirds", action="store_true")
    ap.add_argument("--named", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if not args.hummingbirds and not args.named:
        args.hummingbirds = True
        args.named = True

    settings = load_settings()
    na = settings.night_audio
    cat = Catalog(settings.root)
    kw = dict(
        n_fft=int(na.spectrogram_n_fft or 4096),
        hop=int(na.spectrogram_hop or 256),
        fmin=float(na.spec_fmin),
        fmax=na.spec_fmax,
        noise_percentile=float(na.spec_noise_percentile),
        signal_percentile=float(na.spec_signal_percentile),
        floor_margin_db=float(na.spec_floor_margin_db),
        highpass_hz=float(na.spec_highpass_hz),
        dpi=int(getattr(na, "spectrogram_dpi", 200) or 200),
        dual_panel=bool(getattr(na, "spec_dual_panel", True)),
        bird_fmin=float(getattr(na, "spec_bird_fmin", 1200.0)),
        bird_fmax=float(getattr(na, "spec_bird_fmax", 14000.0)),
    )

    if args.overwrite and args.hummingbirds:
        rows = []
        for name in ("Anna's Hummingbird", "Rufous Hummingbird", "Calliope Hummingbird"):
            rows.extend(cat.events_for_species(name, limit=args.limit))
    else:
        rows = cat.events_missing_spectrogram(limit=max(args.limit * 4, 800))
    chosen = []
    for row in rows:
        if _want(
            str(row.get("species") or ""),
            str(row.get("label") or ""),
            hummingbirds=args.hummingbirds,
            named=args.named,
        ):
            chosen.append(row)
        if len(chosen) >= args.limit:
            break

    # Also scan hummingbird library wavs that never made the catalog spec field
    if args.hummingbirds:
        lib = settings.root / "data" / "library" / "hummingbirds"
        if lib.is_dir():
            for wav in lib.rglob("*.wav"):
                if wav.name.endswith("_web.wav"):
                    continue
                spec = wav.with_name(wav.stem + "_spec.png")
                if spec.is_file():
                    continue
                chosen.append(
                    {
                        "uid": None,
                        "wav": str(wav.relative_to(settings.root)),
                        "species": wav.parent.name.replace("_", " "),
                        "label": wav.stem,
                    }
                )
                if len(chosen) >= args.limit:
                    break

    print(f"candidates={len(chosen)} dry_run={args.dry_run}")
    done = 0
    for row in chosen:
        rel = row.get("wav")
        if not rel:
            continue
        wav = settings.root / str(rel)
        if not wav.is_file():
            continue
        spec = wav.with_name(wav.stem + "_spec.png")
        if spec.is_file() and spec.stat().st_size > 10_000 and not args.overwrite:
            spec_rel = str(spec.relative_to(settings.root))
            if row.get("uid"):
                cat.set_event_media(row["uid"], spectrogram=spec_rel)
            continue
        title = f"{row.get('species') or row.get('label') or wav.stem}"
        print(f"  spec {wav.name}")
        if args.dry_run:
            continue
        try:
            out = save_spectrogram_from_wav(wav, spec, title=title, **kw)
        except Exception as exc:
            print(f"    FAIL {exc}")
            continue
        if out and out.is_file():
            spec_rel = str(out.relative_to(settings.root))
            if row.get("uid"):
                cat.set_event_media(row["uid"], spectrogram=spec_rel)
            else:
                cat.upsert_event(
                    {
                        "wav": str(wav.relative_to(settings.root)),
                        "spectrogram": spec_rel,
                        "species": row.get("species"),
                        "label": row.get("label"),
                    },
                    organize=True,
                )
            done += 1
    print(f"wrote={done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
