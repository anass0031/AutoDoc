"""Document registry (metadata store) on SQLite.

The interface is deliberately small (get / list / upsert / set_status / delete)
so it can be re-implemented on PostgreSQL in V4 without touching callers.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from autodoc.schemas import DocumentRecord, DocumentStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DocumentRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as con:
            con.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30)
        con.execute("PRAGMA journal_mode=WAL")
        return con

    def upsert(self, record: DocumentRecord) -> DocumentRecord:
        with self._lock, self._connect() as con:
            row = con.execute("SELECT created_at FROM documents WHERE document_id=?", (record.document_id,)).fetchone()
            created = row[0] if row else _now()
            record = record.model_copy(update={"created_at": created, "updated_at": _now()})
            con.execute(
                "INSERT INTO documents(document_id, data, status, created_at, updated_at) VALUES(?,?,?,?,?) "
                "ON CONFLICT(document_id) DO UPDATE SET data=excluded.data, status=excluded.status, "
                "updated_at=excluded.updated_at",
                (record.document_id, record.model_dump_json(), record.status.value, created, record.updated_at),
            )
        return record

    def get(self, document_id: str) -> DocumentRecord | None:
        with self._connect() as con:
            row = con.execute("SELECT data FROM documents WHERE document_id=?", (document_id,)).fetchone()
        return DocumentRecord(**json.loads(row[0])) if row else None

    def list(self) -> list[DocumentRecord]:
        with self._connect() as con:
            rows = con.execute("SELECT data FROM documents ORDER BY document_id").fetchall()
        return [DocumentRecord(**json.loads(r[0])) for r in rows]

    def set_status(self, document_id: str, status: DocumentStatus, **fields) -> DocumentRecord | None:
        rec = self.get(document_id)
        if rec is None:
            return None
        return self.upsert(rec.model_copy(update={"status": status, **fields}))

    def delete(self, document_id: str) -> bool:
        with self._lock, self._connect() as con:
            cur = con.execute("DELETE FROM documents WHERE document_id=?", (document_id,))
            return cur.rowcount > 0

    def vehicle_tags(self) -> list[str]:
        return sorted({t for r in self.list() if r.status == DocumentStatus.indexed for t in r.vehicle_tags})

    def vehicle_models(self) -> list[str]:
        return sorted({r.vehicle_model for r in self.list() if r.status == DocumentStatus.indexed})
