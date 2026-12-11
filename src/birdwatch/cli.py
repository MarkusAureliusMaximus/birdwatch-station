"""CLI entrypoint: run station + dashboard."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path

from birdwatch.config import load_settings
from birdwatch.station import Station


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Birdwatch 24/7 station")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Dashboard bind host (default from config; use 127.0.0.1 for local only)",
    )
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="Run capture only without dashboard",
    )
    parser.add_argument(
        "--audio-only",
        action="store_true",
        help="Skip vision loop (lower CPU)",
    )
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Run capture-archive review lab only (port 8788, no live capture)",
    )
    args = parser.parse_args(argv)

    if getattr(args, "archive", False):
        from birdwatch.archive_app import main as archive_main

        return archive_main(
            [
                "--host",
                args.host or "0.0.0.0",
                "--port",
                str(args.port or 8788),
            ]
            + (["--config", str(args.config)] if args.config else [])
        )

    settings = load_settings(args.config)
    settings.ensure_dirs()

    log_path = settings.abs(settings.logging.file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, settings.logging.level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    log = logging.getLogger("birdwatch")

    if args.audio_only:
        settings.vision.enabled = False

    station = Station(settings)
    station.start()

    def _shutdown(*_a):
        log.info("Shutting down...")
        station.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    if args.no_web:
        log.info("Capture running without web UI. Ctrl+C to stop.")
        signal.pause()
        return 0

    import uvicorn
    from birdwatch.web import create_app

    app = create_app(station)
    host = args.host or settings.review.host
    port = args.port or settings.review.port
    log.info(
        "Dashboard http://%s:%s/  (LAN internal; do not expose without auth/TLS)",
        host,
        port,
    )
    # Note: bind 0.0.0.0 is fine on home LAN; for outbound use reverse proxy + auth.
    # Larger thread pool keeps media Range-streaming snappy while BirdNET runs.
    # Keep concurrency modest: each hung client used to pin the event loop.
    # timeout_keep_alive short so dead Wi‑Fi phones release slots quickly.
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        access_log=True,  # see laptop/phone hits in journal while debugging LAN
        timeout_keep_alive=15,
        limit_concurrency=32,
        h11_max_incomplete_event_size=64 * 1024,
    )
    station.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
