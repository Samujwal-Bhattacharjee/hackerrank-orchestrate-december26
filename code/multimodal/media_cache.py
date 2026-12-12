"""SHA-256 content-hashed cache for multimodal image/video creative inspections."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Optional

from config import CREATIVE_CACHE_PATH


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class MediaCache:
    """Thread-safe/atomic JSON cache keyed by content SHA-256 + crop/segment signature."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path or CREATIVE_CACHE_PATH
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.cache_path.exists():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
            except (json.JSONDecodeError, OSError):
                self._data = {}

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache_path)

    @staticmethod
    def make_key(
        file_hashes: list[str],
        crop_top_pct: Optional[float] = None,
        segment_signature: str = "",
    ) -> str:
        joined = "|".join(file_hashes)
        crop_part = f"crop={crop_top_pct:.2f}" if crop_top_pct is not None else "crop=full"
        return f"{joined}::{crop_part}::{segment_signature}"

    def get(self, key: str) -> Optional[dict[str, Any]]:
        with self._lock:
            return self._data.get(key)

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._data[key] = value
            self.save()
