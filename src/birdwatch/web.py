"""Home LAN dashboard + training lab + mic monitor (optional token for external)."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import secrets
from pathlib import Path
from typing import Any
from urllib.parse import quote

import time
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import FileResponse as StarletteFileResponse

from birdwatch.daily_stats import build_daily_summary, _parse_day
from birdwatch.gallery_dedupe import dedupe_items
from birdwatch.media_web import ensure_review_bundle
from birdwatch.station import Station

log = logging.getLogger(__name__)

PKG = Path(__file__).resolve().parent
TEMPLATES = Jinja2Templates(directory=str(PKG / "templates"))

_MIME = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".json": "application/json",
}


class TagBody(BaseModel):
    key: str
    care: bool | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    species: str = ""
    kind: str = ""
    media: dict | None = None


class ListenBody(BaseModel):
    channel: int = -1  # -1 mix, 0..3 channels
    gain: float = 6.0
    agc: bool = True


def _client_ip(request: Request) -> str:
    # Prefer reverse-proxy headers when present (future external link)
    xff = request.headers.get("x-forwarded-for") or ""
    if xff:
        return xff.split(",")[0].strip()
    if request.client:
        return request.client.host or ""
    return ""


def _is_private_ip(ip: str) -> bool:
    if not ip:
        return False
    try:
        addr = ipaddress.ip_address(ip.split("%")[0])
        return bool(
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_reserved
        )
    except ValueError:
        return False


# Dedicated pools — never run heavy work on the uvicorn event-loop thread.
# YOLO/export hold the GIL; if status() also runs there, phones/laptops hang.
_MEDIA_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bw-media")
_HTTP_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="bw-http")

# Short in-memory caches — multi-phone / multi-laptop on home Wi‑Fi
_gallery_cache: dict[str, Any] = {"key": "", "ver": -1, "t": 0.0, "payload": None}
_status_cache: dict[str, Any] = {"key": "", "t": 0.0, "payload": None}
_GALLERY_TTL = 15.0  # seconds — longer under multi-viewer reduces disk thrash
_STATUS_TTL = 2.5  # shared cache so concurrent phone/laptop polls don't pile up

def _summary_from_catalog(cat: dict, day) -> dict:
    """Shape catalog.day_report() for summary.js without scanning JSONL."""
    from datetime import timedelta

    media = cat.get("media") or {}
    hourly_map = {
        int(h["hour"]): int(h["count"])
        for h in (cat.get("by_hour") or [])
        if h.get("hour") is not None
    }
    hourly = [{"hour": h, "count": hourly_map.get(h, 0)} for h in range(24)]
    species = []
    for s in cat.get("species") or []:
        name = str(s.get("species") or "")
        species.append(
            {
                "species": name,
                "scientific": s.get("scientific") or "",
                "count": s.get("count") or 0,
                "max_conf": s.get("max_conf") or 0,
                "avg_conf": s.get("avg_conf") or s.get("max_conf") or 0,
                "max_confidence": s.get("max_conf") or 0,
                "avg_confidence": s.get("avg_conf") or s.get("max_conf") or 0,
                "first_seen": s.get("first_seen"),
                "last_seen": s.get("last_seen"),
            }
        )
    named = [
        s
        for s in species
        if not any(
            x in str(s["species"]).lower()
            for x in ("bird-like", "spectral", "motion", "manual", "heuristic", "sighting")
        )
    ]
    top_events = []
    for e in cat.get("events") or []:
        top_events.append(
            {
                "created": e.get("created"),
                "label": e.get("label"),
                "type": e.get("type"),
                "trigger": e.get("trigger"),
                "night": bool(e.get("night")),
                "duration_sec": e.get("duration_sec"),
                "species": e.get("species"),
                "confidence": e.get("confidence"),
                "wav": e.get("wav"),
                "video": e.get("video"),
                "av_mux": e.get("av_mux"),
                "spectrogram": e.get("spectrogram"),
            }
        )
    top_events.sort(
        key=lambda e: (float(e.get("confidence") or 0), str(e.get("created") or "")),
        reverse=True,
    )
    iso = cat.get("day") or (day.isoformat() if hasattr(day, "isoformat") else str(day))
    try:
        from datetime import date as _date

        dobj = _date.fromisoformat(str(iso)[:10])
    except Exception:
        dobj = day
    return {
        "date": iso,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": "catalog",
        "totals": {
            "events": cat.get("total_events") or 0,
            "audio": media.get("audio_only") or 0,
            "video": media.get("with_video") or 0,
            "av": media.get("av_both") or 0,
            "day": media.get("day") or 0,
            "night": media.get("night") or 0,
            "seen": media.get("seen") or 0,
            "heard": media.get("audio_only") or 0,
            "species": cat.get("species_count") or len(named),
            "species_named": len(named),
        },
        "media": media,
        "species": species,
        "hourly": hourly,
        "hourly_top_species": cat.get("hourly_top_species") or [],
        "top_events": top_events[:40],
        "peak_hour": cat.get("peak_hour"),
        "catalog": cat,
        "prev_date": (dobj - timedelta(days=1)).isoformat(),
        "next_date": (dobj + timedelta(days=1)).isoformat(),
    }


# Card list only needs these keys (cuts Wi‑Fi JSON size ~3–5×)
_GALLERY_CARD_KEYS = (
    "type",
    "label",
    "created",
    "night",
    "trigger",
    "duration_sec",
    "confidence",
    "peak_rms",
    "bird_hits",
    "wav",
    "video",
    "still",
    "zoom",
    "zoom_video",
    "zoom_av",
    "zoom_gallery",
    "closeup",
    "closeup_gallery",
    "closeup_stream",
    "closeup_video",
    "closeup_av",
    "closeup_video_stream",
    "closeup_av_stream",
    "av_mux",
    "spectrogram",
    "mp3",
    "wav_web",
    "play_url",
    "audio_play_url",
    "play_kind",
    "still_stream",
    "zoom_stream",
    "mp3_stream",
    "wav_web_stream",
    "av_mux_stream",
    "video_stream",
    "spectrogram_stream",
    "zoom_video_stream",
    "zoom_av_stream",
    # Seen / heard / shelf automation (card badges + filters)
    "seen_on_camera",
    "video_skipped",
    "shelved",
    "mic",
    "shelf_reason",
    "shelf_dir",
)


def create_app(station: Station) -> FastAPI:
    settings = station.settings
    app = FastAPI(
        title="Birdwatch Station",
        description="Home wildlife monitor — clips, IDs, live feed on the LAN",
        version="0.5.1",
        docs_url="/api/docs",
        redoc_url=None,
    )
    # Compress JSON/CSS/HTML for multi-user Wi‑Fi (skips already-compressed media)
    app.add_middleware(GZipMiddleware, minimum_size=800)
    # Allow any device on the home LAN to fetch media / APIs
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS", "HEAD"],
        allow_headers=["*"],
        expose_headers=[
            "Content-Range",
            "Accept-Ranges",
            "Content-Length",
            "Content-Type",
        ],
    )

    access_token = (getattr(settings.review, "access_token", None) or "").strip()
    lan_open = bool(getattr(settings.review, "lan_open", True))

    class AccessGateMiddleware(BaseHTTPMiddleware):
        """
        When review.access_token is set:
          - private/LAN IPs allowed if lan_open (default)
          - otherwise require ?token= / cookie / Authorization Bearer
        When token is empty: open (typical home use).
        """

        async def dispatch(self, request: Request, call_next):
            if not access_token:
                return await call_next(request)
            path = request.url.path or ""
            # Always allow health-ish and unlock form assets
            if path in ("/api/access", "/favicon.ico") or path.startswith("/static/"):
                return await call_next(request)
            ip = _client_ip(request)
            if lan_open and _is_private_ip(ip):
                return await call_next(request)
            def _tok_ok(got: str) -> bool:
                if not got:
                    return False
                # compare_digest requires equal length — pad via hash-like equality
                a = got.encode("utf-8")
                b = access_token.encode("utf-8")
                if len(a) != len(b):
                    return False
                return secrets.compare_digest(a, b)

            q = request.query_params.get("token") or ""
            cookie = request.cookies.get("bw_token") or ""
            auth = request.headers.get("authorization") or ""
            bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            hdr = request.headers.get("x-birdwatch-token") or ""
            ok = _tok_ok(q) or _tok_ok(cookie) or _tok_ok(bearer) or _tok_ok(hdr)
            if ok:
                response = await call_next(request)
                if _tok_ok(q):
                    response.set_cookie(
                        "bw_token",
                        access_token,
                        httponly=True,
                        samesite="lax",
                        max_age=60 * 60 * 24 * 30,
                        path="/",
                    )
                return response
            if path.startswith("/api/") or path.startswith("/media") or path.startswith("/ws"):
                return Response(
                    content='{"detail":"unauthorized — set access token"}',
                    status_code=401,
                    media_type="application/json",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            # HTML unlock page
            html = (
                "<!doctype html><meta name=viewport content='width=device-width,initial-scale=1'>"
                "<title>Birdwatch unlock</title>"
                "<body style='font-family:system-ui;background:#0e1410;color:#e8f0ea;"
                "display:flex;min-height:100vh;align-items:center;justify-content:center'>"
                "<form method=GET style='background:#1a2420;padding:1.5rem;border-radius:12px;"
                "max-width:22rem;width:100%'>"
                "<h1 style='font-size:1.1rem;margin:0 0 0.5rem'>Birdwatch</h1>"
                "<p style='opacity:.8;font-size:.9rem'>Enter access token for remote link</p>"
                f"<input type=hidden name=next value='{path}' />"
                "<input name=token type=password placeholder=token required "
                "style='width:100%;padding:.6rem;border-radius:8px;border:1px solid #345;"
                "background:#0e1410;color:#e8f0ea' />"
                "<button style='margin-top:.75rem;width:100%;padding:.6rem;border:0;"
                "border-radius:8px;background:#2d6a4f;color:#fff;font-weight:600'>"
                "Unlock</button></form>"
                "<script>document.querySelector('form').onsubmit=function(e){"
                "e.preventDefault();var t=this.token.value;"
                "location.href='/?token='+encodeURIComponent(t);};</script>"
                "</body>"
            )
            return HTMLResponse(html, status_code=401)

    if access_token:
        app.add_middleware(AccessGateMiddleware)

    static_dir = PKG / "static"
    static_dir.mkdir(exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    media_root = settings.root / "data"
    media_root.mkdir(parents=True, exist_ok=True)
    # Keep StaticFiles for general media; dedicated /api/file for Range + download headers
    app.mount("/media", StaticFiles(directory=str(media_root)), name="media")

    def _page_ctx(request: Request, **extra: Any) -> dict:
        host = request.headers.get("host") or f"0.0.0.0:{settings.review.port}"
        pub = (getattr(settings.review, "public_base_url", None) or "").rstrip("/")
        ctx = {
            "request": request,
            "station": settings.station.name,
            "page_size": settings.review.page_size,
            "live_snapshot_ms": getattr(settings.review, "live_snapshot_ms", 800),
            # Snapshot-first (Frigate-style). Continuous MJPEG is opt-in only.
            "prefer_mjpeg": bool(getattr(settings.review, "prefer_mjpeg", False)),
            "mjpeg_fps": float(getattr(settings.review, "mjpeg_fps", 4.0)),
            "access_host": host,
            "public_base_url": pub,
            "lite_default": False,
            "token_required": bool(access_token) and not (
                lan_open and _is_private_ip(_client_ip(request))
            ),
        }
        ctx.update(extra)
        return ctx

    def _safe_media_path(rel: str) -> Path:
        """Resolve a relative data path under media_root (no path escape)."""
        rel = (rel or "").replace("\\", "/").lstrip("/")
        if rel.startswith("data/"):
            rel = rel[len("data/") :]
        # block traversal
        parts = Path(rel).parts
        if ".." in parts or rel.startswith("/"):
            raise HTTPException(status_code=400, detail="bad path")
        path = (media_root / rel).resolve()
        root = media_root.resolve()
        if not str(path).startswith(str(root)):
            raise HTTPException(status_code=400, detail="path outside media")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        return path

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> Any:
        lite = request.query_params.get("lite") in ("1", "true", "yes")
        return TEMPLATES.TemplateResponse(
            request,
            "index.html",
            _page_ctx(
                request,
                nav="live",
                lite_default=lite,
                page_size=min(
                    24 if lite else settings.review.page_size,
                    settings.review.page_size,
                ),
            ),
        )

    @app.get("/lite", response_class=HTMLResponse)
    async def lite_index(request: Request) -> Any:
        """Wi‑Fi-friendly dashboard: clips first, slow JPEG live, small payloads."""
        return TEMPLATES.TemplateResponse(
            request,
            "index.html",
            _page_ctx(
                request,
                nav="live",
                lite_default=True,
                page_size=20,
                live_snapshot_ms=500,
            ),
        )

    @app.get("/audio", response_class=HTMLResponse)
    async def audio_page(request: Request) -> Any:
        # Lab page only — start FFT/waterfall monitor on demand
        try:
            station.ensure_audio_monitor()
        except Exception:
            log.exception("ensure_audio_monitor")
        return TEMPLATES.TemplateResponse(
            request, "audio.html", _page_ctx(request, nav="audio")
        )

    @app.get("/train", response_class=HTMLResponse)
    async def train_page(request: Request) -> Any:
        return TEMPLATES.TemplateResponse(
            request, "train.html", _page_ctx(request, nav="train")
        )

    @app.get("/summary", response_class=HTMLResponse)
    async def summary_page(request: Request) -> Any:
        return TEMPLATES.TemplateResponse(
            request, "summary.html", _page_ctx(request, nav="summary")
        )

    @app.get("/spectrograms", response_class=HTMLResponse)
    async def spectrograms_page(request: Request) -> Any:
        return TEMPLATES.TemplateResponse(
            request, "spectrograms.html", _page_ctx(request, nav="spectrograms")
        )

    @app.get("/api/catalog/spectrograms")
    async def api_catalog_spectrograms(
        limit: int = Query(18, ge=1, le=48),
        offset: int = Query(0, ge=0, le=20000),
        species: str | None = None,
        day: str | None = Query(None),
        q: str = Query(""),
    ) -> dict:
        page = station.catalog.spectrogram_page(
            species=species or None,
            day=day or None,
            offset=offset,
            limit=limit,
            q=q or "",
        )
        items = []
        for row in page.get("items") or []:
            it = dict(row)
            for key in ("spectrogram", "wav", "wav_web", "mp3", "still", "zoom", "video"):
                if it.get(key):
                    it[key + "_stream"] = _stream_url(it[key])
            items.append(it)
        page["items"] = items
        return page

    @app.get("/api/stats/day")
    async def api_stats_day(
        day: str | None = Query(None, description="YYYY-MM-DD (default today)"),
    ) -> dict:
        d = _parse_day(day)
        # Prefer catalog when indexed; fall back to JSONL scan
        try:
            cat = station.catalog.day_report(d.isoformat())
            if cat.get("total_events", 0) > 0:
                # Catalog-only — do not rescan events.jsonl + 3k sidecars
                return _summary_from_catalog(cat, d)
        except Exception:
            log.exception("catalog day_report failed")
        out = build_daily_summary(settings.root, d)
        out["source"] = "jsonl"
        return out

    @app.get("/api/catalog/overview")
    async def api_catalog_overview() -> dict:
        return station.catalog.stats_overview()

    @app.get("/api/catalog/day")
    async def api_catalog_day(
        day: str | None = Query(None, description="YYYY-MM-DD"),
    ) -> dict:
        d = _parse_day(day)
        return station.catalog.day_report(d.isoformat())

    @app.get("/api/catalog/species")
    async def api_catalog_species(
        named_only: bool = Query(True),
        limit: int = Query(100, ge=1, le=500),
    ) -> dict:
        rows = station.catalog.species_list(named_only=named_only, limit=limit)
        return {"items": rows, "count": len(rows)}

    @app.get("/api/catalog/search")
    async def api_catalog_search(
        q: str = Query(""),
        day: str | None = Query(None),
        species: str | None = Query(None),
        limit: int = Query(50, ge=1, le=200),
    ) -> dict:
        rows = station.catalog.search(q=q, day=day, species=species, limit=limit)
        return {"items": rows, "count": len(rows)}

    @app.get("/api/catalog/trend")
    async def api_catalog_trend(days: int = Query(14, ge=1, le=90)) -> dict:
        return {"days": days, "items": station.catalog.trend(days=days)}

    @app.post("/api/catalog/reindex")
    async def api_catalog_reindex(
        organize: bool = Query(True),
        limit: int = Query(0, ge=0, le=5000),
    ) -> dict:
        """Re-scan events.jsonl + detections into catalog (safe to re-run)."""
        from birdwatch.daily_stats import load_all_events

        events = load_all_events(settings.root)
        events.sort(key=lambda e: str(e.get("created") or ""))
        if limit:
            events = events[-limit:]
        n = station.catalog.backfill(events, organize=organize)
        return {
            "indexed": n,
            "overview": station.catalog.stats_overview(),
        }

    @app.get("/api/status")
    async def api_status(
        request: Request,
        lite: bool = Query(True, description="Skip heavy fields for Wi‑Fi polls"),
    ) -> dict:
        """
        Dashboard heartbeat. Always prefers cache; builds off the event loop.

        Phone/laptop hangs were caused by sync station.status() (incl. training
        export) running on the uvicorn thread under YOLO GIL contention.
        """
        now = time.time()
        try:
            station.note_viewer_hit()
        except Exception:
            pass
        # Default lite for multi-user Wi‑Fi
        cache_key = "lite" if lite else "full"
        cached = _status_cache.get("payload")
        if (
            _status_cache.get("key") == cache_key
            and cached is not None
            and (now - float(_status_cache.get("t") or 0)) < _STATUS_TTL
        ):
            return cached  # type: ignore[return-value]

        loop = asyncio.get_running_loop()
        try:
            if lite:
                st = await asyncio.wait_for(
                    loop.run_in_executor(_HTTP_POOL, station.status_lite),
                    timeout=4.0,
                )
            else:
                st = await asyncio.wait_for(
                    loop.run_in_executor(_HTTP_POOL, station.status),
                    timeout=6.0,
                )
        except (asyncio.TimeoutError, Exception) as e:
            log.warning("status build failed/timeout (%s) — serving cache/fallback", e)
            if cached is not None:
                return cached  # type: ignore[return-value]
            return {
                "ok": False,
                "stale": True,
                "station": settings.station.name,
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "note": "status busy — retry",
                "audio": {"live": None},
                "video": {"fps": 0},
                "memory": {"pressure": True},
            }

        st["live_snapshot_ms"] = getattr(settings.review, "live_snapshot_ms", 800)
        st["capture_fps"] = (st.get("video") or {}).get("fps")
        host = request.headers.get("host") or f"0.0.0.0:{settings.review.port}"
        base = str(request.base_url).rstrip("/")
        pub = (getattr(settings.review, "public_base_url", None) or "").rstrip("/")
        st["access"] = {
            "host": host,
            "url": base,
            "lan_url": f"http://{host}",
            "public_base_url": pub or None,
            "token_configured": bool(access_token),
            "lan_open": lan_open,
            "client_ip": _client_ip(request),
            "client_is_lan": _is_private_ip(_client_ip(request)),
            "stream_hint": "Use /api/file?path=… (Range + HEAD) for clips on any home device",
            "lite_url": f"http://{host}/lite",
        }
        if pub and access_token:
            st["access"]["external_link_template"] = f"{pub}/?token=YOUR_TOKEN"
        _status_cache["key"] = cache_key
        _status_cache["t"] = now
        _status_cache["payload"] = st
        return st

    @app.get("/api/access")
    async def api_access(request: Request) -> dict:
        """Non-secret access metadata for the dashboard share panel."""
        host = request.headers.get("host") or f"0.0.0.0:{settings.review.port}"
        pub = (getattr(settings.review, "public_base_url", None) or "").rstrip("/")
        return {
            "lan_url": f"http://{host}",
            "public_base_url": pub or None,
            "token_configured": bool(access_token),
            "lan_open": lan_open,
            "external_ready": bool(pub and access_token),
            "note": (
                "Home: open lan_url on any phone/PC on Wi‑Fi. "
                "External: set review.access_token + public_base_url behind a tunnel/proxy."
            ),
        }

    @app.api_route("/api/file", methods=["GET", "HEAD"])
    async def api_file(
        request: Request,
        path: str = Query(..., description="Relative path under data/, e.g. clips/video/x.mp4"),
        download: bool = Query(False),
    ) -> Response:
        """
        Stream clip media with byte-Range support for Wi‑Fi / phone browsers.

        Uses Starlette FileResponse (sendfile-friendly) with headers tuned for
        progressive HTML5 audio/video. HEAD is required by many mobile players.
        """
        fpath = _safe_media_path(path)
        mime = _MIME.get(fpath.suffix.lower(), "application/octet-stream")
        # Prefer smaller stream siblings when client asks for play (not download)
        if not download and fpath.suffix.lower() in (".wav", ".mp4"):
            # Prefer prebuilt web mp3 next to archive wav
            if fpath.suffix.lower() == ".wav" and not fpath.name.endswith("_web.wav"):
                mp3 = fpath.with_name(fpath.stem + "_web.mp3")
                web = fpath.with_name(fpath.stem + "_web.wav")
                if mp3.is_file():
                    fpath, mime = mp3, "audio/mpeg"
                elif web.is_file():
                    fpath, mime = web, "audio/wav"
            if fpath.suffix.lower() == ".mp4" and not fpath.name.endswith("_av.mp4"):
                av = fpath.with_name(fpath.stem + "_av.mp4")
                if av.is_file() and av.stat().st_size < fpath.stat().st_size:
                    fpath, mime = av, "video/mp4"

        headers = {
            "Accept-Ranges": "bytes",
            # Short cache so gallery refreshes stay fresh; still helps Wi‑Fi retries
            "Cache-Control": "public, max-age=120, immutable" if download else "public, max-age=600",
            "X-Content-Type-Options": "nosniff",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Expose-Headers": (
                "Content-Range, Accept-Ranges, Content-Length, Content-Type"
            ),
            "X-Accel-Buffering": "no",
            # Hint that body can be progressive
            "Connection": "keep-alive",
        }
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{fpath.name}"'
        else:
            # Inline so browsers stream rather than "download" UI
            headers["Content-Disposition"] = f'inline; filename="{fpath.name}"'

        # FileResponse handles Range (206) correctly; keep it off the event-loop
        # by returning immediately (Starlette streams from disk).
        return StarletteFileResponse(
            path=str(fpath),
            media_type=mime,
            filename=None,  # we set Content-Disposition above
            headers=headers,
            stat_result=fpath.stat(),
        )

    @app.get("/api/review")
    async def api_review(
        video: str | None = Query(None),
        audio: str | None = Query(None),
        force: bool = Query(False),
    ) -> dict:
        """
        Ensure a browser-safe review bundle exists (480p H.264 + mono AAC + web WAV).
        Heavy ffmpeg work runs in a thread pool so audio streaming is not blocked.
        """
        if force and video:
            # drop existing review so ensure regenerates
            rel = video.replace("\\", "/").lstrip("/")
            if rel.startswith("data/"):
                rel = rel[len("data/") :]
            av = media_root / Path(rel).with_name(Path(rel).stem + "_av.mp4")
            try:
                av.unlink(missing_ok=True)
            except Exception:
                pass
        # Prefer quick path: if web mp3 already exists, skip ffmpeg rebuild
        loop = asyncio.get_event_loop()
        try:
            bundle = await asyncio.wait_for(
                loop.run_in_executor(
                    _MEDIA_POOL,
                    lambda: ensure_review_bundle(
                        settings.root, video_rel=video, audio_rel=audio
                    ),
                ),
                timeout=45.0,
            )
        except asyncio.TimeoutError:
            log.warning("ensure_review_bundle timed out video=%s audio=%s", video, audio)
            bundle = {
                "av_mux": None,
                "wav_web": None,
                "mp3": None,
                "video": video,
                "wav": audio,
            }
            # Best-effort: discover existing siblings without encode
            if audio:
                try:
                    from birdwatch.media_web import ensure_review_bundle as _erb  # noqa

                    # light discovery via web sibling paths
                    root = settings.root
                    ap = root / audio if not str(audio).startswith("/") else Path(audio)
                    if not ap.is_file() and str(audio).startswith("data/"):
                        ap = root / audio
                    web = ap.with_name(ap.stem + "_web.wav") if ap.suffix else None
                    if web and web.is_file():
                        bundle["wav_web"] = str(web.relative_to(root)).replace("\\", "/")
                        mp3 = web.with_suffix(".mp3")
                        if mp3.is_file():
                            bundle["mp3"] = str(mp3.relative_to(root)).replace("\\", "/")
                except Exception:
                    pass
        out = dict(bundle)
        for key in ("av_mux", "wav_web", "video", "wav"):
            if out.get(key):
                out[key + "_stream"] = _stream_url(str(out[key]))
                out[key + "_url"] = _media_url(str(out[key]))
        for key in ("mp3",):
            if out.get(key):
                out[key + "_stream"] = _stream_url(str(out[key]))
                out[key + "_url"] = _media_url(str(out[key]))
        out["play_url"] = (
            out.get("av_mux_stream")
            or out.get("mp3_stream")
            or out.get("wav_web_stream")
            or out.get("video_stream")
            or out.get("wav_stream")
        )
        # Prefer mp3 for in-page HTML5 audio (most reliable on phones)
        out["audio_play_url"] = (
            out.get("mp3_stream")
            or out.get("wav_web_stream")
            or out.get("wav_stream")
        )
        return out

    @app.get("/api/live.jpg")
    async def api_live(
        annotated: bool = Query(True),
        max_w: int = Query(720, ge=320, le=1280),
        quality: int = Query(58, ge=35, le=90),
        lite: bool = Query(False),
    ) -> Response:
        # Pre-encoded buffer — never re-encode on HTTP thread (multi-viewer safe).
        _ = max_w, quality, lite
        try:
            station.note_viewer_hit()
        except Exception:
            pass
        data = station.live_jpeg(annotated=annotated)
        if not data:
            raise HTTPException(
                status_code=503,
                detail="No live frame yet",
                headers={
                    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                    "Retry-After": "1",
                },
            )
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
                "X-Accel-Buffering": "no",
                "X-Live-Ts": str(time.time()),
            },
        )

    @app.get("/api/live.mjpeg")
    async def api_live_mjpeg(
        annotated: bool = Query(True),
        lite: bool = Query(False),
        fps: float = Query(4.0, ge=1.0, le=12.0),
    ) -> StreamingResponse:
        """
        Multipart MJPEG from pre-encoded buffers.

        Hard cap on concurrent streams so 2–3 LAN viewers cannot saturate RAM/CPU.
        Prefer JPEG poll (default dashboard) for multi-user homes.
        """
        if not station.mjpeg_client_enter():
            raise HTTPException(
                status_code=503,
                detail="Too many live streams — use snapshot mode or try again",
                headers={"Retry-After": "5", "Cache-Control": "no-store"},
            )

        # Cap rate: lite phones ~2fps; desktop ~4fps; multi-viewer shed further
        cap = 2.0 if lite else 4.0
        try:
            if station.multi_viewer_busy():
                cap = min(cap, 2.5)
        except Exception:
            pass
        period = 1.0 / max(1.0, min(cap, fps))

        async def gen():
            misses = 0
            last_data: bytes | None = None
            try:
                while True:
                    try:
                        data = station.live_jpeg(annotated=annotated)
                        if data:
                            misses = 0
                            if data is not last_data and data != last_data:
                                last_data = data
                                yield (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    b"Content-Length: "
                                    + str(len(data)).encode()
                                    + b"\r\n\r\n"
                                    + data
                                    + b"\r\n"
                                )
                        else:
                            misses += 1
                        await asyncio.sleep(period if misses < 5 else period * 2)
                    except asyncio.CancelledError:
                        break
                    except Exception:
                        log.exception("mjpeg frame failed")
                        await asyncio.sleep(0.5)
            finally:
                try:
                    station.mjpeg_client_leave()
                except Exception:
                    pass

        return StreamingResponse(
            gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/closeup/rotate")
    async def api_closeup_rotate(
        deg: float = Query(..., ge=0, le=359.9),
    ) -> dict:
        if not station.closeup:
            raise HTTPException(status_code=404, detail="Close-up camera off")
        val = station.closeup.set_rotate(deg)
        return {"ok": True, "rotate": val}

    @app.post("/api/closeup/focus/calibrate")
    async def api_closeup_calibrate() -> dict:
        if not station.closeup:
            raise HTTPException(status_code=404, detail="Close-up camera off")
        station.closeup.request_calibrate()
        return {"ok": True, "state": "queued"}

    @app.post("/api/closeup/focus")
    async def api_closeup_focus(
        value: int = Query(..., ge=0, le=250),
    ) -> dict:
        if not station.closeup:
            raise HTTPException(status_code=404, detail="Close-up camera off")
        got = station.closeup.set_focus(value)
        if got is None:
            raise HTTPException(status_code=503, detail="Focus set failed")
        return {"ok": True, "focus": got}

    @app.get("/api/closeup/portrait.jpg")
    async def api_closeup_portrait() -> Response:
        if not station.closeup:
            raise HTTPException(status_code=404, detail="Close-up camera off")
        data = station.closeup.latest_portrait_jpeg()
        if not data:
            raise HTTPException(status_code=404, detail="No close-up portrait")
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/closeup.jpg")
    async def api_closeup() -> Response:
        """Live Logitech close-up JPEG (already rotated on the capture thread)."""
        try:
            station.note_viewer_hit()
        except Exception:
            pass
        data = station.live_closeup_jpeg()
        if not data:
            raise HTTPException(
                status_code=503,
                detail="No close-up frame yet",
                headers={
                    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                    "Retry-After": "1",
                },
            )
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/zoom.jpg")
    async def api_zoom(
        max_w: int = Query(480, ge=160, le=960),
        quality: int = Query(70, ge=40, le=90),
    ) -> Response:
        data = station.zoom_jpeg()
        if not data:
            raise HTTPException(status_code=404, detail="No zoom crop")
        # Optional re-encode smaller for Wi‑Fi (zoom already small; pass-through ok)
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/events/log")
    async def api_events_log(limit: int = Query(40, ge=1, le=200)) -> dict:
        """Tail of append-only events.jsonl — deduped by shared media paths."""
        path = settings.root / "data" / "events.jsonl"
        rows: list[dict] = []
        if path.exists():
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
                # Read more than limit so dedupe still fills the feed
                for line in lines[-(limit * 4) :]:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        continue
            except Exception:
                log.exception("read events.jsonl")
        rows.reverse()  # newest first
        rows = dedupe_items(rows, limit=limit)
        return {"items": rows, "count": len(rows)}

    def _enrich_gallery_rows(
        items: list[dict], *, prepare: bool, slim: bool, limit: int
    ) -> list[dict]:
        media_index = _build_media_index(media_root)
        enriched: list[dict] = []
        for it in items:
            row = dict(it)
            _enrich_web_siblings(row, media_root, index=media_index)
            if prepare and (row.get("video") or row.get("wav")):
                try:
                    bundle = ensure_review_bundle(
                        settings.root,
                        video_rel=row.get("video"),
                        audio_rel=row.get("wav"),
                    )
                    for k, v in bundle.items():
                        if v:
                            row[k] = v
                except Exception:
                    log.exception("prepare review bundle")
            has_v = bool(row.get("video") or row.get("av_mux"))
            has_a = bool(row.get("wav") or row.get("wav_web") or row.get("mp3"))
            if has_v and has_a:
                row["type"] = "av_event"
            hits = row.get("bird_hits")
            if isinstance(hits, list) and len(hits) > 3:
                row["bird_hits"] = hits[:3]
            # Explicit media role for cleaner UI filters/cards
            if not row.get("media_role"):
                row["media_role"] = (
                    "av"
                    if has_v and has_a
                    else ("video" if has_v else ("audio" if has_a else "still"))
                )
            trig = str(row.get("trigger") or "")
            if row.get("seen_on_camera") is None:
                row["seen_on_camera"] = trig in (
                    "vision_presence",
                    "closeup_presence",
                    "night_ir_motion",
                ) or has_v
            tkey = station.training.key_for(row)
            row["training_key"] = tkey
            try:
                ann = station.training.get(tkey)
                if ann:
                    row["training"] = ann
            except Exception:
                pass
            enriched.append(row)
        enriched = dedupe_items(enriched, limit=limit)
        out: list[dict] = []
        for row in enriched:
            for key in (
                "wav",
                "wav_web",
                "mp3",
                "spectrogram",
                "video",
                "still",
                "zoom",
                "zoom_video",
                "zoom_av",
                "closeup",
                "closeup_video",
                "closeup_av",
                "av_mux",
            ):
                if row.get(key):
                    row[key + "_stream"] = _stream_url(row[key])
                    if not slim:
                        row[key + "_url"] = _media_url(row[key])
                        row[key + "_download"] = _stream_url(row[key], download=True)
            row["play_url"] = (
                row.get("av_mux_stream")
                or row.get("mp3_stream")
                or row.get("wav_web_stream")
                or row.get("wav_stream")
                or row.get("video_stream")
            )
            row["audio_play_url"] = (
                row.get("mp3_stream")
                or row.get("wav_web_stream")
                or row.get("wav_stream")
            )
            row["play_kind"] = (
                "av"
                if row.get("av_mux") or (row.get("video") and row.get("wav"))
                else (
                    "video"
                    if row.get("video")
                    else (
                        "audio"
                        if row.get("wav") or row.get("wav_web") or row.get("mp3")
                        else "image"
                    )
                )
            )
            if slim:
                keys = list(_GALLERY_CARD_KEYS) + [
                    "media_role",
                    "uid",
                    "species",
                    "scientific",
                    "confidence",
                    "hour",
                    "day",
                    "training_key",
                    "training",
                ]
                row = {k: row[k] for k in keys if k in row}
            out.append(row)
        return out

    def _build_gallery(
        limit: int,
        kind: str | None,
        prepare: bool,
        slim: bool,
        *,
        offset: int = 0,
        day: str | None = None,
        q: str = "",
        source: str = "auto",
    ) -> dict:
        """
        Prefer catalog for day-paged review (whole day without loading 500 in RAM).
        Fall back to live in-memory gallery for "now" / empty catalog days.
        """
        use_catalog = source in ("catalog", "auto")
        page_meta: dict = {}
        items: list[dict] = []
        if use_catalog:
            try:
                page = station.catalog.list_page(
                    day=day,
                    kind=kind,
                    offset=offset,
                    limit=limit,
                    q=q or "",
                )
                items = page.get("items") or []
                page_meta = {
                    "total": page.get("total", 0),
                    "offset": page.get("offset", offset),
                    "pages": page.get("pages", 1),
                    "page": page.get("page", 1),
                    "has_more": page.get("has_more", False),
                    "media_counts": page.get("media_counts") or {},
                    "source": "catalog",
                    "day": page.get("day") or day,
                }
                # If catalog empty for "today" with no day filter, fall back live
                if not items and not day and offset == 0 and source == "auto":
                    use_catalog = False
            except Exception:
                log.exception("catalog list_page failed")
                use_catalog = False

        if not use_catalog or (not items and source == "live"):
            # Live ring: apply offset in Python after filter
            raw_limit = min(500, max(limit + offset, limit * 3, 48))
            live = station.gallery(limit=raw_limit, kind=kind)
            total_live = len(live)
            items = live[offset : offset + limit]
            page_meta = {
                "total": total_live,
                "offset": offset,
                "pages": max(1, (total_live + limit - 1) // limit),
                "page": (offset // limit) + 1 if limit else 1,
                "has_more": offset + len(items) < total_live,
                "media_counts": {},
                "source": "live",
                "day": day,
            }

        out = _enrich_gallery_rows(items, prepare=prepare, slim=slim, limit=limit)
        return {
            "items": out,
            "count": len(out),
            "page_size": limit,
            "limit": limit,
            "slim": slim,
            "kind": kind or "",
            **page_meta,
        }

    @app.get("/api/gallery")
    async def api_gallery(
        limit: int = Query(24, ge=1, le=48),
        offset: int = Query(0, ge=0, le=5000),
        kind: str | None = None,
        day: str | None = Query(
            None, description="YYYY-MM-DD — page whole day from catalog"
        ),
        q: str = Query("", description="Optional text filter"),
        source: str = Query(
            "auto",
            description="auto | catalog | live",
        ),
        prepare: bool = Query(
            False,
            description="If true, build missing review A/V (slower first open)",
        ),
        slim: bool = Query(
            True,
            description="Return card-sized fields only (faster multi-user Wi‑Fi)",
        ),
    ) -> dict:
        ver = station.gallery_version
        cache_key = (
            f"{limit}|{offset}|{kind or ''}|{day or ''}|{q}|{source}|"
            f"{int(prepare)}|{int(slim)}|{ver if source == 'live' else 'cat'}"
        )
        now = time.time()
        # Only cache first page of live/auto briefly (day pages change slowly)
        if (
            not prepare
            and offset == 0
            and not q
            and _gallery_cache.get("key") == cache_key
            and _gallery_cache.get("payload") is not None
            and (now - float(_gallery_cache.get("t") or 0)) < _GALLERY_TTL
        ):
            return _gallery_cache["payload"]  # type: ignore[return-value]

        loop = asyncio.get_event_loop()
        try:
            payload = await asyncio.wait_for(
                loop.run_in_executor(
                    _MEDIA_POOL,
                    lambda: _build_gallery(
                        limit,
                        kind,
                        prepare,
                        slim,
                        offset=offset,
                        day=day,
                        q=q,
                        source=source,
                    ),
                ),
                timeout=8.0 if not prepare else 20.0,
            )
        except asyncio.TimeoutError:
            log.warning("gallery build timed out — returning empty/cached")
            if (
                _gallery_cache.get("key") == cache_key
                and _gallery_cache.get("payload")
            ):
                return _gallery_cache["payload"]  # type: ignore[return-value]
            return {
                "items": [],
                "count": 0,
                "page_size": limit,
                "limit": limit,
                "offset": offset,
                "total": 0,
                "slim": slim,
                "timeout": True,
            }
        if not prepare and offset == 0 and not q:
            _gallery_cache["key"] = cache_key
            _gallery_cache["ver"] = ver
            _gallery_cache["t"] = now
            _gallery_cache["payload"] = payload
        return payload

    @app.post("/api/clip/audio")
    async def api_clip_audio(seconds: float = Query(10.0, ge=1.0, le=120.0)) -> dict:
        meta = station.manual_audio_clip(seconds=seconds)
        if not meta:
            raise HTTPException(status_code=500, detail="Clip failed (empty buffer?)")
        return meta

    @app.get("/api/audio/spectrum")
    async def api_spectrum(
        light: bool = Query(True, description="Small mix-only payload for remote UI"),
        full: bool = Query(False, description="Include per-channel waterfalls"),
        meter: bool = Query(
            False,
            description="Tiny level-only JSON (lab only — main dashboard does not poll this)",
        ),
    ) -> dict:
        # On-demand: do not force 20Hz FFT unless someone is using the mic lab
        station.ensure_audio_monitor()
        if meter:
            snap = station.audio_monitor.snapshot(light=True, meter_only=True)
        else:
            snap = station.audio_monitor.snapshot(light=light and not full)
        if not snap:
            return {
                "ok": False,
                "stale": True,
                "levels": [],
                "mix_level": 0.0,
                "mix_db": -120.0,
                "note": "monitor not ready",
            }
        return snap

    @app.post("/api/audio/listen")
    async def api_listen(body: ListenBody) -> dict:
        station.ensure_audio_monitor()
        station.audio_monitor.set_listen(
            channel=body.channel, gain=body.gain, agc=body.agc
        )
        return {
            "ok": True,
            "channel": body.channel,
            "gain": body.gain,
            "agc": body.agc,
        }

    @app.get("/api/audio/listen.pcm")
    async def api_listen_pcm(
        seconds: float = Query(0.25, ge=0.05, le=2.0),
        channel: int = Query(-1),
        gain: float = Query(6.0, ge=0.1, le=24.0),
    ) -> Response:
        """PCM for mic lab only (not used by main dashboard)."""
        station.ensure_audio_monitor()
        station.audio_monitor.set_listen(channel=channel, gain=gain, agc=True)
        pcm, sr, _ = station.audio_monitor.pcm_chunk(seconds)
        if not pcm:
            raise HTTPException(status_code=503, detail="no audio")
        return Response(
            content=pcm,
            media_type="application/octet-stream",
            headers={
                "X-Sample-Rate": str(sr),
                "X-Channels": "1",
                "X-Format": "s16le",
                "Cache-Control": "no-store",
            },
        )

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket) -> None:
        """
        Mic lab WebSocket only (spectrum + optional PCM listen).
        Main dashboard never opens this — listen is opt-in on /audio.
        """
        station.ensure_audio_monitor()
        await ws.accept()
        listen = False
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=0.05)
                except asyncio.TimeoutError:
                    msg = None
                if msg is not None:
                    if msg.get("type") == "websocket.disconnect":
                        break
                    if "text" in msg and msg["text"]:
                        try:
                            cmd = json.loads(msg["text"])
                            if "channel" in cmd or "gain" in cmd or "agc" in cmd:
                                station.audio_monitor.set_listen(
                                    channel=int(cmd.get("channel", -1)),
                                    gain=float(cmd.get("gain", 6.0)),
                                    agc=bool(cmd.get("agc", True)),
                                )
                            if "listen" in cmd:
                                listen = bool(cmd["listen"])
                        except Exception:
                            pass

                snap = station.audio_monitor.snapshot(light=True)
                if snap:
                    await ws.send_text(json.dumps({"type": "spectrum", **snap}))

                if listen:
                    pcm, sr, _ = station.audio_monitor.pcm_chunk(0.12)
                    if pcm:
                        hdr = b"PCM0" + int(sr).to_bytes(4, "little")
                        await ws.send_bytes(hdr + pcm)
                    await asyncio.sleep(0.08)
                else:
                    await asyncio.sleep(0.14)
        except WebSocketDisconnect:
            pass
        except Exception:
            log.exception("ws/audio closed")
        finally:
            try:
                await ws.close()
            except Exception:
                pass

    # ---- Training lab ----
    @app.get("/api/training")
    async def training_list() -> dict:
        return {
            "items": station.training.list_all(),
            "export": station.training.export_training_set()["counts"],
        }

    @app.get("/api/training/export")
    async def training_export() -> dict:
        return station.training.export_training_set()

    @app.post("/api/training/tag")
    async def training_tag(body: TagBody) -> dict:
        return station.training.upsert(
            body.key,
            media=body.media,
            tags=body.tags,
            care=body.care,
            notes=body.notes,
            species=body.species,
            kind=body.kind,
        )

    @app.delete("/api/training/{key:path}")
    async def training_delete(key: str) -> dict:
        ok = station.training.delete(key)
        if not ok:
            raise HTTPException(status_code=404, detail="not found")
        return {"ok": True}

    @app.get("/health")
    async def health() -> dict:
        # Never touch station locks — pure liveness for phones/watchdog
        return {
            "ok": True,
            "station": settings.station.name,
            "t": time.time(),
        }

    @app.get("/api/ping")
    async def api_ping() -> dict:
        return {"ok": True, "t": time.time()}

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        t0 = time.time()
        client = _client_ip(request)
        try:
            resp = await call_next(request)
        except RuntimeError as e:
            # Client disconnect mid-request (common on flaky Wi‑Fi) — don't 500 the logs
            if "No response returned" in str(e):
                log.warning(
                    "client disconnect ip=%s path=%s after=%.2fs",
                    client,
                    request.url.path,
                    time.time() - t0,
                )
                return Response(status_code=204)
            raise
        except Exception:
            log.exception("request failed path=%s ip=%s", request.url.path, client)
            return Response(
                content='{"detail":"server busy"}',
                status_code=503,
                media_type="application/json",
                headers={"Retry-After": "2"},
            )
        if resp is not None:
            resp.headers["X-Content-Type-Options"] = "nosniff"
            resp.headers["X-Frame-Options"] = "SAMEORIGIN"
            resp.headers["Referrer-Policy"] = "no-referrer"
            resp.headers["X-Birdwatch-Access"] = "internal"
            # Log remote clients so we can confirm laptop/phone reach the station
            if client and client not in ("127.0.0.1", "::1") and not client.startswith(
                "10.0.0.85"
            ):
                log.info(
                    "http ip=%s %s %s status=%s ms=%.0f",
                    client,
                    request.method,
                    request.url.path,
                    getattr(resp, "status_code", "?"),
                    (time.time() - t0) * 1000,
                )
        return resp

    return app


def _media_url(rel: str) -> str:
    rel = rel.replace("\\", "/")
    if rel.startswith("data/"):
        return "/media/" + rel[len("data/") :]
    if rel.startswith("/"):
        return rel
    return "/media/" + rel


def _stream_url(rel: str, *, download: bool = False) -> str:
    """URL via /api/file for reliable Range seeking on LAN browsers."""
    rel = rel.replace("\\", "/").lstrip("/")
    if rel.startswith("data/"):
        rel = rel[len("data/") :]
    q = quote(rel, safe="/")
    base = f"/api/file?path={q}"
    return base + ("&download=1" if download else "")


_media_index_cache: dict[str, Any] = {"t": 0.0, "root": "", "index": None}


def _build_media_index(media_root: Path) -> dict[str, list[Path]]:
    """
    One directory scan → timestamp → files. Avoids per-card glob of huge clip dirs
    (was making gallery multi-second for every phone on Wi‑Fi).

    Cached ~20s — clip dirs grow slowly vs dashboard poll rate.
    """
    import re

    now = time.time()
    root = media_root.resolve()
    root_s = str(root)
    if (
        _media_index_cache.get("index") is not None
        and _media_index_cache.get("root") == root_s
        and (now - float(_media_index_cache.get("t") or 0)) < 20.0
    ):
        return _media_index_cache["index"]  # type: ignore[return-value]

    ts_re = re.compile(r"(20\d{6}_\d{6})")
    index: dict[str, list[Path]] = {}
    for sub in ("audio", "video", "stills"):
        d = root / "clips" / sub
        if not d.is_dir():
            continue
        try:
            for p in d.iterdir():
                if not p.is_file():
                    continue
                m = ts_re.search(p.name)
                if not m:
                    continue
                index.setdefault(m.group(1), []).append(p)
        except Exception:
            continue
    _media_index_cache["t"] = now
    _media_index_cache["root"] = root_s
    _media_index_cache["index"] = index
    return index


def _enrich_web_siblings(
    row: dict, media_root: Path, *, index: dict[str, list[Path]] | None = None
) -> None:
    """
    Discover browser-safe siblings (web wav, mp3, av mux, zoom) for a gallery card.
    Prefer exact path siblings; fall back to prebuilt timestamp index (no globs).
    """
    import re

    root = media_root.resolve()
    ts_re = re.compile(r"(20\d{6}_\d{6})")

    def strip_data(rel: str) -> str:
        rel = rel.replace("\\", "/").lstrip("/")
        if rel.startswith("data/"):
            rel = rel[len("data/") :]
        return rel

    def exists_rel(rel: str) -> bool:
        return (root / strip_data(rel)).is_file()

    def to_data_rel(p: Path) -> str:
        try:
            return "data/" + str(p.relative_to(root)).replace("\\", "/")
        except Exception:
            return str(p)

    # Exact siblings next to known paths (cheap os.stat)
    wav = row.get("wav")
    if wav and not row.get("wav_web"):
        rel = strip_data(wav)
        web = Path(rel).with_name(Path(rel).stem + "_web.wav")
        if exists_rel(str(web)):
            row["wav_web"] = to_data_rel(root / web)
    if wav and not row.get("mp3"):
        for cand in (
            Path(strip_data(str(row.get("wav_web") or wav))).with_suffix(".mp3"),
            Path(strip_data(wav)).with_name(Path(strip_data(wav)).stem + "_web.mp3"),
        ):
            if exists_rel(str(cand)):
                row["mp3"] = to_data_rel(root / cand)
                break

    vid = row.get("video")
    if vid and not row.get("av_mux"):
        rel = strip_data(vid)
        av = Path(rel).with_name(Path(rel).stem + "_av.mp4")
        if exists_rel(str(av)):
            row["av_mux"] = to_data_rel(root / av)

    # Timestamp index for mismatched stems (no directory glob per card)
    if index is None:
        index = {}
    blob = " ".join(
        str(row.get(k) or "")
        for k in ("wav", "video", "label", "created", "av_mux", "still")
    )
    m = ts_re.search(blob)
    if m:
        files = index.get(m.group(1), [])
        if files:
            if not row.get("av_mux"):
                avs = [
                    p
                    for p in files
                    if p.name.endswith("_av.mp4") and "zoom" not in p.name
                ]
                if avs:
                    row["av_mux"] = to_data_rel(avs[0])
                elif not row.get("video"):
                    vids = [
                        p
                        for p in files
                        if p.suffix == ".mp4"
                        and "_av" not in p.name
                        and "_raw" not in p.name
                        and "zoom" not in p.name
                    ]
                    if vids:
                        row["video"] = to_data_rel(vids[0])
            if not row.get("still"):
                stills = [
                    p
                    for p in files
                    if p.suffix.lower() in (".jpg", ".jpeg") and "_zoom" not in p.name
                ]
                if stills:
                    row["still"] = to_data_rel(stills[0])
            if not row.get("zoom"):
                zooms = [p for p in files if p.name.endswith("_zoom.jpg")]
                if zooms:
                    row["zoom"] = to_data_rel(zooms[0])
            if not row.get("zoom_video"):
                zvs = [
                    p
                    for p in files
                    if p.name.endswith("_zoom.mp4") and "_zoom_av" not in p.name
                ]
                if zvs:
                    row["zoom_video"] = to_data_rel(zvs[0])
            if not row.get("zoom_av"):
                zavs = [p for p in files if p.name.endswith("_zoom_av.mp4")]
                if zavs:
                    row["zoom_av"] = to_data_rel(zavs[0])
            if not row.get("mp3"):
                mp3s = [p for p in files if p.name.endswith("_web.mp3")]
                if mp3s:
                    row["mp3"] = to_data_rel(mp3s[0])
            if not row.get("wav_web"):
                webs = [p for p in files if p.name.endswith("_web.wav")]
                if webs:
                    row["wav_web"] = to_data_rel(webs[0])

    if row.get("av_mux") and row.get("wav"):
        row["type"] = "av_event"
