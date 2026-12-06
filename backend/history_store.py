"""Lightweight JSON persistence for completed prediction history."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DATA_DIR = Path(__file__).resolve().parent / "data"
HISTORY_FILE = DATA_DIR / "predictions.json"


class PredictionHistoryStore:
    def __init__(self, file_path: Path = HISTORY_FILE) -> None:
        self.file_path = file_path
        self._lock = threading.Lock()
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.file_path.exists():
            self._write_all([])

    def _read_all(self) -> List[Dict[str, Any]]:
        try:
            with self.file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def _write_all(self, items: List[Dict[str, Any]]) -> None:
        tmp = self.file_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(items, f, indent=2)
        tmp.replace(self.file_path)

    def list_entries(self, model_filter: Optional[str] = None, search: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = self._read_all()

        if model_filter and model_filter != "all":
            items = [item for item in items if item.get("model_selection") == model_filter]

        if search:
            q = search.strip().lower()
            if q:
                items = [
                    item
                    for item in items
                    if q in str(item.get("filename", "")).lower()
                    or q in str(item.get("secondary_filename", "")).lower()
                    or q in str(item.get("predicted_action", "")).lower()
                    or q in str(item.get("predicted_severity", "")).lower()
                ]

        return items

    def get_entry(self, entry_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            items = self._read_all()
        for item in items:
            if item.get("id") == entry_id:
                return item
        return None

    def add_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        record = {
            "id": entry.get("id") or str(uuid.uuid4()),
            "created_at": entry.get("created_at") or datetime.now(timezone.utc).isoformat(),
            **entry,
        }
        with self._lock:
            items = self._read_all()
            items.insert(0, record)
            # Keep history bounded cleanly
            items = items[:200]
            self._write_all(items)
        return record

    def delete_entry(self, entry_id: str) -> bool:
        with self._lock:
            items = self._read_all()
            new_items = [item for item in items if item.get("id") != entry_id]
            if len(new_items) == len(items):
                return False
            self._write_all(new_items)
            return True
