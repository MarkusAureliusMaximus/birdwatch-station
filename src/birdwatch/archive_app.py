"""
Standalone Capture Archive + Training Lab (port 8788 by default).

Separate from the live dashboard so heavy review does not compete with 24/7
capture. Reads catalog.db + data/clips only — does NOT start Kinect/mics/models
unless you explicitly run a train-export job.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from birdwatch.catalog import Catalog
from birdwatch.config import Settings, load_settings
from birdwatch.training import TrainingStore

log = logging.getLogger(__name__)

_PKG = Path(__file__).resolve().parent
_SAFE = re.compile(r"[^A-Za-z0-9._+\-]+")


class TagUpdate(BaseModel):
    uid: str
    species: str | None = None
    scientific: str | None = None
    label: str | None = None
    kind: str | None = None  # bird | human | mechanical | mammal | other | review
    care: bool | None = None  # True=positive train, False=ignore/negative
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None
    shelved: bool | None = None


class BulkTag(BaseModel):
    uids: list[str]
    species: str | None = None
    kind: str | None = None
    care: bool | None = None
    tags: list[str] = Field(default_factory=list)


def create_archive_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    settings.ensure_dirs()
    catalog = Catalog(settings.root)
    training = TrainingStore(settings.root)
    templates = Jinja2Templates(directory=str(_PKG / "templates"))
    app = FastAPI(
        title="Birdwatch Capture Archive",
        description="Review all captures · correct tags · train locally",
        version="1.0.0",
    )
    app.mount(
        "/static",
        StaticFiles(directory=str(_PKG / "static")),
        name="static",
    )

    def _abs_media(rel: str | None) -> Path | None:
        if not rel:
            return None
        rel = str(rel).replace("\\", "/").lstrip("/")
        if ".." in rel.split("/"):
            return None
        # Only serve capture media trees (not config, venv, secrets)
        allowed_prefixes = (
            "data/clips/",
            "data/library/",
            "data/shelf/",
            "data/live/",
            "data/detections/",
        )
        if not any(rel.startswith(p) for p in allowed_prefixes):
            if not rel.startswith("data/"):
                rel = "data/" + rel.lstrip("/")
            if not any(rel.startswith(p) for p in allowed_prefixes):
                return None
        p = settings.root / rel
        return p if p.is_file() else None

    def _ann_key(row: dict[str, Any]) -> str:
        # Same order as TrainingStore.key_for / live /train page
        return str(
            TrainingStore.key_for(row)
            or row.get("uid")
            or ""
        )

    def _enrich(row: dict[str, Any]) -> dict[str, Any]:
        from urllib.parse import quote

        out = dict(row)
        key = _ann_key(out)
        ann = training.get(key)
        if not ann and out.get("uid"):
            ann = training.get(str(out["uid"]))
        if not ann and out.get("wav"):
            ann = training.get(str(out["wav"]))
        if ann:
            out["annotation"] = ann
            out["care"] = ann.get("care")
            out["tags"] = ann.get("tags") or []
            out["notes"] = ann.get("notes")
            if ann.get("species"):
                out["corrected_species"] = ann["species"]
            if ann.get("kind"):
                out["corrected_kind"] = ann["kind"]
        out["annotation_key"] = key
        # Stream URLs relative to archive host
        for k in (
            "wav",
            "wav_web",
            "mp3",
            "video",
            "av_mux",
            "spectrogram",
            "still",
            "zoom",
            "closeup",
            "closeup_video",
            "closeup_av",
        ):
            if out.get(k):
                out[f"{k}_url"] = f"/media?path={quote(str(out[k]), safe='/')}"
        return out

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "archive.html",
            {
                "station": settings.station.name,
            },
        )

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "ok": True,
            "service": "archive",
            "station": settings.station.name,
            "time": datetime.now().isoformat(timespec="seconds"),
            "root": str(settings.root),
        }

    @app.get("/api/stats")
    async def stats() -> dict:
        overview = catalog.stats_overview()
        train = training.export_training_set()["counts"]
        return {**overview, "training": train}

    @app.get("/api/species")
    async def species(limit: int = Query(400, ge=1, le=2000)) -> dict:
        groups = catalog.species_groups(limit=limit)
        return {"items": groups, "count": len(groups)}

    @app.get("/api/events")
    async def events(
        q: str = "",
        species: str = "",
        day: str | None = None,
        night: bool | None = None,
        has_video: bool | None = None,
        kind: str | None = None,
        limit: int = Query(48, ge=1, le=200),
        offset: int = Query(0, ge=0),
    ) -> dict:
        # species filter uses dedicated query; general search uses all_events
        if species:
            rows = catalog.events_for_species(species, limit=limit, offset=offset)
            # Approximate total via a wider fetch count from species_groups
            total = offset + len(rows)
            for g in catalog.species_groups(limit=500):
                if (g.get("name") or "") == species:
                    total = int(g.get("count") or total)
                    break
            return {
                "items": [_enrich(r) for r in rows],
                "total": total,
                "limit": limit,
                "offset": offset,
            }
        rows, total = catalog.all_events(
            limit=limit,
            offset=offset,
            q=q,
            day=day,
            night=night,
            has_video=has_video,
            kind=kind,
        )
        return {
            "items": [_enrich(r) for r in rows],
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/event/{uid}")
    async def event_one(uid: str) -> dict:
        row = catalog.get_event(uid)
        if not row:
            raise HTTPException(404, "event not found")
        out = _enrich(row)
        # Parse bird_hits
        try:
            if out.get("bird_hits_json"):
                out["bird_hits"] = json.loads(out["bird_hits_json"])
        except Exception:
            out["bird_hits"] = []
        return out

    @app.post("/api/tag")
    async def tag_one(body: TagUpdate) -> dict:
        """Correct species/kind and store training annotation."""
        updated = catalog.update_event_fields(
            body.uid,
            species=body.species,
            scientific=body.scientific,
            label=body.label,
            kind=body.kind,
            notes_extra={"notes": body.notes} if body.notes else None,
        )
        if updated is None:
            # Still allow annotation-only if event not in catalog yet
            updated = {"uid": body.uid}

        media = {
            k: updated.get(k)
            for k in ("wav", "video", "av_mux", "spectrogram", "still")
            if updated.get(k)
        }
        # Prefer media-path key matching live TrainingStore
        key = _ann_key({**updated, "uid": body.uid})
        if body.care is None and body.notes == "__clear_care__":
            ann = training.clear_care(str(key)) or {}
        else:
            ann = training.upsert(
                str(key),
                media=media,
                tags=body.tags or None,
                care=body.care,
                notes=body.notes if body.notes != "__clear_care__" else None,
                species=body.species,
                kind=body.kind,
            )
        # Optional: write sidecar correction next to detection
        try:
            corr_dir = settings.root / "data" / "training" / "corrections"
            corr_dir.mkdir(parents=True, exist_ok=True)
            side = {
                "uid": body.uid,
                "updated": datetime.now().isoformat(timespec="seconds"),
                "species": body.species,
                "kind": body.kind,
                "care": body.care,
                "tags": body.tags,
                "notes": body.notes,
                "shelved": body.shelved,
                "media": media,
            }
            safe = _SAFE.sub("_", body.uid)[:40]
            with open(corr_dir / f"{safe}.json", "w", encoding="utf-8") as f:
                json.dump(side, f, indent=2)
        except Exception:
            log.debug("correction sidecar failed", exc_info=True)

        return {"ok": True, "event": _enrich(updated), "annotation": ann}

    @app.post("/api/tag/bulk")
    async def tag_bulk(body: BulkTag) -> dict:
        n = 0
        for uid in body.uids:
            try:
                catalog.update_event_fields(
                    uid, species=body.species, kind=body.kind
                )
                training.upsert(
                    uid,
                    tags=body.tags or None,
                    care=body.care,
                    species=body.species,
                    kind=body.kind,
                )
                n += 1
            except Exception:
                log.exception("bulk tag %s", uid)
        return {"ok": True, "updated": n}

    @app.get("/api/training/export")
    async def training_export() -> dict:
        """Export care/ignore sets for local fine-tune or re-label jobs."""
        data = training.export_training_set()
        # Write a snapshot for offline trainers
        out_dir = settings.root / "data" / "training" / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"training_export_{ts}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        data["export_path"] = str(path.relative_to(settings.root))
        return data

    @app.post("/api/training/run-local")
    async def training_run_local() -> dict:
        """
        Lightweight local 'training' pass:
        - Export care/ignore sets
        - Build a simple JSONL dataset of (wav path, label) for future ONNX fine-tune
        Does not download models or call the cloud.
        """
        data = training.export_training_set()
        out_dir = settings.root / "data" / "training" / "datasets"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        pos_path = out_dir / f"positive_{ts}.jsonl"
        neg_path = out_dir / f"negative_{ts}.jsonl"
        n_pos = n_neg = 0
        with open(pos_path, "w", encoding="utf-8") as fp:
            for row in data["care"]:
                media = row.get("media") or {}
                wav = media.get("wav") or row.get("key")
                if not wav:
                    continue
                rec = {
                    "wav": wav,
                    "species": row.get("species") or "bird",
                    "kind": row.get("kind") or "bird",
                    "tags": row.get("tags") or [],
                    "care": True,
                }
                fp.write(json.dumps(rec) + "\n")
                n_pos += 1
        with open(neg_path, "w", encoding="utf-8") as fn:
            for row in data["ignore"]:
                media = row.get("media") or {}
                wav = media.get("wav") or row.get("key")
                if not wav:
                    continue
                rec = {
                    "wav": wav,
                    "species": row.get("species") or "nonbird",
                    "kind": row.get("kind") or "ignore",
                    "tags": row.get("tags") or [],
                    "care": False,
                }
                fn.write(json.dumps(rec) + "\n")
                n_neg += 1
        # Manifest for future fine-tune scripts
        manifest = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "positive": str(pos_path.relative_to(settings.root)),
            "negative": str(neg_path.relative_to(settings.root)),
            "counts": {"positive": n_pos, "negative": n_neg},
            "note": (
                "Local dataset only. Fine-tune BirdNET/Perch offline with your "
                "own trainer when ready; live station keeps using stock models."
            ),
        }
        man_path = out_dir / f"manifest_{ts}.json"
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return {
            "ok": True,
            "manifest": str(man_path.relative_to(settings.root)),
            **manifest,
        }

    @app.get("/media")
    async def media(path: str) -> FileResponse:
        p = _abs_media(path)
        if p is None:
            raise HTTPException(404, "media not found")
        # Stay under project root
        try:
            p.resolve().relative_to(settings.root.resolve())
        except Exception:
            raise HTTPException(403, "path outside root")
        mt, _ = mimetypes.guess_type(str(p))
        return FileResponse(
            p,
            media_type=mt or "application/octet-stream",
            filename=None,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Disposition": f'inline; filename="{p.name}"',
                "Cache-Control": "public, max-age=600",
            },
        )

    @app.get("/api/days")
    async def days() -> dict:
        with catalog._lock:
            conn = catalog._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT day, COUNT(*) AS c
                    FROM events GROUP BY day ORDER BY day DESC LIMIT 60
                    """
                ).fetchall()
                return {"items": [dict(r) for r in rows]}
            finally:
                conn.close()

    return app


def main(argv: list[str] | None = None) -> int:
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Birdwatch capture archive (no live capture)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    settings = load_settings(args.config)
    app = create_archive_app(settings)
    log.info(
        "Archive lab http://%s:%s/  (all captures · tags · training)",
        args.host,
        args.port,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
