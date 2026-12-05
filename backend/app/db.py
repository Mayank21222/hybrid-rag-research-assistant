from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'queued',
    error TEXT,
    is_demo INTEGER NOT NULL DEFAULT 0,
    stored_path TEXT,
    created_at TEXT NOT NULL,
    indexed_at TEXT,
    chunk_size INTEGER,
    chunk_overlap INTEGER,
    extraction_notes TEXT,
    progress INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page INTEGER,
    section TEXT,
    text TEXT NOT NULL,
    contextual_text TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    injection_suspected INTEGER NOT NULL DEFAULT 0,
    injection_patterns TEXT,
    start_char INTEGER,
    end_char INTEGER
);

CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
CREATE INDEX IF NOT EXISTS idx_documents_sha ON documents(sha256);

CREATE TABLE IF NOT EXISTS query_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    mode TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    answerable INTEGER,
    abstained INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    """Small SQLite repository with one connection per operation.

    SQLite plus a persistent volume is a deliberate single-node choice for the
    public demo. It keeps deployment free/cheap and survives process restarts.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._write_lock, self.connection() as conn:
            conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ reads
    def list_documents(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY is_demo DESC, created_at DESC"
            ).fetchall()
            return [dict(row) for row in rows]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_document_by_sha(self, sha256: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
            ).fetchone()
            return dict(row) if row else None

    def list_chunks(self, document_id: str | None = None) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if document_id:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                    (document_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chunks ORDER BY document_id, chunk_index"
                ).fetchall()
            return [dict(row) for row in rows]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})", chunk_ids
            ).fetchall()
            by_id = {row["id"]: dict(row) for row in rows}
            return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def counts(self) -> dict[str, int]:
        with self.connection() as conn:
            docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            indexed = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE status = 'indexed'"
            ).fetchone()[0]
            chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            demo = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE is_demo = 1"
            ).fetchone()[0]
            total_bytes = conn.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM documents"
            ).fetchone()[0]
            failed = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE status = 'failed'"
            ).fetchone()[0]
            return {
                "documents": docs,
                "indexed_documents": indexed,
                "chunks": chunks,
                "demo_documents": demo,
                "total_bytes": int(total_bytes),
                "failed_documents": failed,
            }

    def meta_get(self, key: str) -> str | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT value FROM app_meta WHERE key = ?", (key,)
            ).fetchone()
            return row["value"] if row else None

    def meta_set(self, key: str, value: str) -> None:
        with self._write_lock, self.connection() as conn:
            conn.execute(
                "INSERT INTO app_meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # ----------------------------------------------------------------- writes
    def create_document(self, document: dict[str, Any]) -> None:
        columns = [
            "id",
            "title",
            "filename",
            "file_type",
            "sha256",
            "size_bytes",
            "page_count",
            "status",
            "is_demo",
            "stored_path",
            "created_at",
            "chunk_size",
            "chunk_overlap",
            "progress",
        ]
        values = [document.get(col) for col in columns]
        with self._write_lock, self.connection() as conn:
            placeholders = ",".join("?" for _ in columns)
            conn.execute(
                f"INSERT INTO documents ({','.join(columns)}) VALUES ({placeholders})",
                values,
            )

    def update_document(self, document_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "title",
            "filename",
            "file_type",
            "size_bytes",
            "page_count",
            "chunk_count",
            "status",
            "error",
            "stored_path",
            "indexed_at",
            "chunk_size",
            "chunk_overlap",
            "extraction_notes",
            "progress",
        }
        fields = {k: v for k, v in fields.items() if k in allowed}
        if not fields:
            return
        assignments = ", ".join(f"{key} = ?" for key in fields)
        with self._write_lock, self.connection() as conn:
            conn.execute(
                f"UPDATE documents SET {assignments} WHERE id = ?",
                [*fields.values(), document_id],
            )

    def replace_chunks(self, document_id: str, chunks: list[dict[str, Any]]) -> None:
        with self._write_lock, self.connection() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    id, document_id, chunk_index, page, section, text,
                    contextual_text, token_count, injection_suspected,
                    injection_patterns, start_char, end_char
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk["id"],
                        document_id,
                        chunk["chunk_index"],
                        chunk.get("page"),
                        chunk.get("section"),
                        chunk["text"],
                        chunk["contextual_text"],
                        chunk.get("token_count", 0),
                        1 if chunk.get("injection_suspected") else 0,
                        chunk.get("injection_patterns"),
                        chunk.get("start_char"),
                        chunk.get("end_char"),
                    )
                    for chunk in chunks
                ],
            )

    def delete_document(self, document_id: str) -> None:
        with self._write_lock, self.connection() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    def log_query(
        self,
        query: str,
        mode: str,
        latency_ms: float,
        answerable: bool | None,
        abstained: bool | None,
    ) -> None:
        with self._write_lock, self.connection() as conn:
            conn.execute(
                "INSERT INTO query_log(query, mode, latency_ms, answerable, abstained, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    query[:2000],
                    mode,
                    latency_ms,
                    None if answerable is None else int(answerable),
                    None if abstained is None else int(abstained),
                    utc_now(),
                ),
            )

    def recent_queries(self, limit: int = 10) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM query_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]
