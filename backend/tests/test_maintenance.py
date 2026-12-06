from __future__ import annotations

import sqlite3
from pathlib import Path

from app.db import Database
from app.rate_limit import MemoryRateLimiter, build_rate_limiter

LEGACY_DOCUMENTS = """
CREATE TABLE documents (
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
"""

LEGACY_CHUNKS = """
CREATE TABLE chunks (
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
"""


def _legacy_database(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(LEGACY_DOCUMENTS + LEGACY_CHUNKS)
    conn.executescript(
        "INSERT INTO documents (id, title, filename, file_type, sha256, created_at) "
        "VALUES ('d1', 'Legacy', 'legacy.txt', 'txt', 'abc', '2026-01-01T00:00:00+00:00');"
        "INSERT INTO chunks (id, document_id, chunk_index, text, contextual_text) "
        "VALUES ('c1', 'd1', 0, 'Legacy text', 'Legacy text');"
    )
    conn.commit()
    conn.close()


def test_legacy_sha_constraint_is_migrated_without_breaking_foreign_keys(tmp_path):
    path = tmp_path / "app.db"
    _legacy_database(path)

    db = Database(path)
    db.init_schema()

    with db.connection() as conn:
        documents_sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'documents'"
        ).fetchone()["sql"]
        assert "sha256 text not null unique" not in " ".join(documents_sql.split()).lower()
        foreign_keys = [tuple(row) for row in conn.execute("PRAGMA foreign_key_list(chunks)")]
        assert foreign_keys[0][2] == "documents"
        # The old bug left this referencing the dropped temporary table.
        conn.execute(
            "INSERT INTO chunks (id, document_id, chunk_index, text, contextual_text) "
            "VALUES ('c2', 'd1', 1, 'More text', 'More text')"
        )

    assert db.counts()["documents"] == 1
    assert db.counts()["chunks"] == 2


def test_interrupted_sha_migration_is_recovered(tmp_path):
    path = tmp_path / "app.db"
    _legacy_database(path)

    # Simulate a crash after the rename but before the table was rebuilt.
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE documents RENAME TO documents_legacy_sha")
    conn.executescript(LEGACY_DOCUMENTS)
    conn.commit()
    conn.close()

    db = Database(path)
    db.init_schema()

    assert db.counts()["documents"] == 1
    with db.connection() as conn:
        foreign_keys = [tuple(row) for row in conn.execute("PRAGMA foreign_key_list(chunks)")]
        assert foreign_keys[0][2] == "documents"
        conn.execute(
            "INSERT INTO chunks (id, document_id, chunk_index, text, contextual_text) "
            "VALUES ('c2', 'd1', 1, 'Recovered', 'Recovered')"
        )


def test_identical_content_from_another_session_is_a_separate_document(client):
    payload = b"Shared public file that two different sessions may upload."
    first = client.post(
        "/api/documents/upload",
        headers={"X-Session-Id": "a" * 24},
        files={"file": ("shared.txt", payload, "text/plain")},
        data={"wait": "true"},
    )
    second = client.post(
        "/api/documents/upload",
        headers={"X-Session-Id": "b" * 24},
        files={"file": ("shared.txt", payload, "text/plain")},
        data={"wait": "true"},
    )
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    # Neither upload echoes the other session's document, and neither fails.
    assert first.json()["duplicate"] is False
    assert second.json()["duplicate"] is False
    assert first.json()["id"] != second.json()["id"]

    listed_a = client.get("/api/documents", headers={"X-Session-Id": "a" * 24}).json()
    listed_b = client.get("/api/documents", headers={"X-Session-Id": "b" * 24}).json()
    assert [doc["id"] for doc in listed_a["documents"]] == [first.json()["id"]]
    assert [doc["id"] for doc in listed_b["documents"]] == [second.json()["id"]]


def test_snapshot_restores_corpus_into_a_fresh_instance(settings, tmp_path):
    from app.state import RAGState

    snapshot_path = tmp_path / "snapshot.json"
    settings.snapshot_path = snapshot_path
    first = RAGState(settings)
    document, _ = first.ingestion.ingest_upload(
        b"The Atlas API rate limit is 600 requests per minute.",
        "api.txt",
        "text/plain",
        title="API Guide",
        sync=True,
    )
    snapshot = first.export_snapshot()
    assert snapshot_path.exists()
    assert snapshot["documents"] and snapshot["chunks"]
    document_id = document["id"]

    fresh_settings = settings.model_copy(update={"data_dir": tmp_path / "restored"})
    restored = RAGState(fresh_settings)
    assert restored.db.get_document(document_id)["status"] == "indexed"
    assert restored.db.counts()["chunks"] >= 1
    assert restored.vector_store.count() == restored.db.counts()["chunks"]
    result = restored.retriever.search("Atlas API rate limit", mode="hybrid", top_k=3)
    assert result.results
    assert result.results[0].document_title == "API Guide"


def test_snapshot_import_restores_the_public_demo_corpus(settings, tmp_path):
    from app.state import RAGState

    demo_settings = settings.model_copy(
        update={"demo_seed": True, "data_dir": tmp_path / "demo"}
    )
    state = RAGState(demo_settings)
    assert state.db.counts()["demo_documents"] > 0

    result = state.import_snapshot({"documents": [], "chunks": []})
    assert result["demo_documents_seeded"] > 0
    assert state.db.counts()["demo_documents"] > 0
    assert state.vector_store.count() == state.db.counts()["chunks"]


def test_snapshot_autosaves_after_upload_and_delete(settings, tmp_path):
    import json

    from app.main import create_app
    from fastapi.testclient import TestClient

    snapshot_path = tmp_path / "autosave.json"
    settings.snapshot_path = snapshot_path

    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/documents/upload",
            files={"file": ("note.txt", b"A note that must survive a restart.", "text/plain")},
            data={"wait": "true"},
        )
        assert response.status_code == 200
        document_id = response.json()["id"]
        payload = json.loads(snapshot_path.read_text())
        assert any(doc["id"] == document_id for doc in payload["documents"])

        assert client.delete(f"/api/documents/{document_id}").status_code == 200
        payload = json.loads(snapshot_path.read_text())
        assert all(doc["id"] != document_id for doc in payload["documents"])


def test_garbage_collection_removes_expired_uploads(settings):
    from app.state import RAGState

    settings.upload_ttl_hours = 1
    state = RAGState(settings)
    document, _ = state.ingestion.ingest_upload(
        b"An upload that is older than the retention window.",
        "old.txt",
        "text/plain",
        title="Old Upload",
        sync=True,
    )
    with state.db.connection() as conn:
        conn.execute(
            "UPDATE documents SET created_at = '2020-01-01T00:00:00+00:00' WHERE id = ?",
            (document["id"],),
        )
    result = state.ingestion.garbage_collect()
    assert result["removed_documents"] == 1
    assert state.db.counts()["documents"] == 0
    assert state.vector_store.count() == 0


def test_admin_endpoints_require_the_admin_token(client):
    assert client.get("/api/admin/snapshot").status_code == 403
    assert client.post("/api/admin/snapshot", json={}).status_code == 403
    assert client.post("/api/admin/gc").status_code == 403


def test_memory_rate_limiter_enforces_its_window():
    limiter = MemoryRateLimiter(limit=2)
    assert limiter.allow("client", now=1000.0)
    assert limiter.allow("client", now=1001.0)
    assert not limiter.allow("client", now=1002.0)
    # A different client has its own bucket, and the window resets.
    assert limiter.allow("other", now=1002.0)
    assert limiter.allow("client", now=1062.0)


def test_upstash_rate_limiter_falls_back_to_memory_on_error():
    from app.rate_limit import UpstashRateLimiter

    limiter = UpstashRateLimiter(
        "http://127.0.0.1:1", "token", limit=2, prefix="test"
    )
    assert limiter.backend == "upstash"
    assert limiter.allow("client", now=1000.0)
    assert limiter.allow("client", now=1001.0)
    assert not limiter.allow("client", now=1002.0)


def test_rate_limiter_falls_back_to_memory_without_redis(settings):
    from app.config import Settings

    configured = Settings(rate_limit_backend="redis", redis_url=None)
    limiter = build_rate_limiter(configured, 5, "ask")
    assert limiter.backend == "memory"
