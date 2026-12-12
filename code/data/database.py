"""Read-only SQLite connection utilities for the 8 dataset databases."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from config import SQLITE_FILES


class ReadOnlyDatabaseManager:
    """Manages read-only SQLite connections without modifying starter files."""

    def __init__(self, db_paths: dict[str, Path] | None = None) -> None:
        self.db_paths = db_paths or dict(SQLITE_FILES)

    @contextmanager
    def connect(self, db_name: str) -> Iterator[sqlite3.Connection]:
        """Open a single SQLite database in strict read-only URI mode."""
        if db_name not in self.db_paths:
            raise KeyError(f"Unknown database '{db_name}'")
        path = self.db_paths[db_name]
        if not path.exists():
            raise FileNotFoundError(f"Missing SQLite database: {path}")
        uri = path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def query(self, db_name: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute a read-only SELECT query and return rows as plain dicts."""
        with self.connect(db_name) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

