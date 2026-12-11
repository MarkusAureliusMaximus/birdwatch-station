"""Local training annotations: tag clips (care / ignore / labels)."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any


class TrainingStore:
    def __init__(self, root: Path) -> None:
        self.path = root / "data" / "training" / "annotations.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {"version": 1, "items": {}}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                with open(self.path, encoding="utf-8") as f:
                    self._data = json.load(f)
            except Exception:
                self._data = {"version": 1, "items": {}}
        if "items" not in self._data:
            self._data["items"] = {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)
        tmp.replace(self.path)

    @staticmethod
    def key_for(item: dict) -> str:
        return (
            item.get("av_mux")
            or item.get("video")
            or item.get("wav")
            or item.get("still")
            or item.get("created")
            or str(time.time())
        )

    def get(self, key: str) -> dict | None:
        with self._lock:
            return self._data["items"].get(key)

    def list_all(self) -> list[dict]:
        with self._lock:
            return list(self._data["items"].values())

    def upsert(
        self,
        key: str,
        *,
        media: dict | None = None,
        tags: list[str] | None = None,
        care: bool | None = None,
        notes: str | None = None,
        species: str | None = None,
        kind: str | None = None,
    ) -> dict:
        with self._lock:
            row = dict(self._data["items"].get(key) or {"key": key})
            if media:
                row["media"] = media
            if tags is not None:
                row["tags"] = sorted(set(tags))
            if care is not None:
                # Use a sentinel: pass care as object() cannot — callers use True/False;
                # to clear, pass tags with special handling via delete_care flag in notes
                # or set care key removal when notes == "__clear_care__" ... simpler:
                row["care"] = bool(care)
            # Allow explicit clear: notes=="__clear_care__" handled by delete below
            if notes is not None:
                row["notes"] = notes
            if species is not None:
                row["species"] = species
            if kind is not None:
                row["kind"] = kind
            row["updated"] = datetime.now().isoformat(timespec="seconds")
            if "created" not in row:
                row["created"] = row["updated"]
            self._data["items"][key] = row
            self._save()
            return row

    def delete(self, key: str) -> bool:
        with self._lock:
            if key in self._data["items"]:
                del self._data["items"][key]
                self._save()
                return True
            return False

    def clear_care(self, key: str) -> dict | None:
        """Remove care flag but keep other tags/notes."""
        with self._lock:
            row = self._data["items"].get(key)
            if not row:
                return None
            row = dict(row)
            row.pop("care", None)
            row["updated"] = datetime.now().isoformat(timespec="seconds")
            self._data["items"][key] = row
            self._save()
            return row

    def export_training_set(self) -> dict:
        """Split care / ignore for future fine-tuning."""
        with self._lock:
            care, ignore, unlabeled = [], [], []
            for row in self._data["items"].values():
                if row.get("care") is True:
                    care.append(row)
                elif row.get("care") is False:
                    ignore.append(row)
                else:
                    unlabeled.append(row)
            return {
                "care": care,
                "ignore": ignore,
                "unlabeled": unlabeled,
                "counts": {
                    "care": len(care),
                    "ignore": len(ignore),
                    "unlabeled": len(unlabeled),
                },
            }
