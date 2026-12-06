from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .bm25_index import BM25Index
from .config import Settings
from .db import Database, utc_now
from .embeddings import Embedder
from .extractors import ExtractionError, chunk_document, detect_file_type, extract_document
from .retrieval import Retriever
from .text_utils import clean_text
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class IngestionError(ValueError):
    pass


def safe_filename(filename: str) -> str:
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return name[:120] or "document"


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25: BM25Index,
        retriever: Retriever,
    ):
        self.settings = settings
        self.db = db
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25 = bm25
        self.retriever = retriever
        # Re-entrant so reindex() can hold it while calling index_document().
        self._index_lock = threading.RLock()
        self.settings.resolved_upload_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ uploads
    def ingest_upload(
        self,
        data: bytes,
        filename: str,
        content_type: str | None,
        title: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        sync: bool = False,
        owner_token: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        if not data:
            raise IngestionError("The uploaded file is empty.")
        if len(data) > self.settings.max_upload_mb * 1024 * 1024:
            raise IngestionError(
                f"File is larger than the {self.settings.max_upload_mb} MB limit."
            )
        try:
            file_type = detect_file_type(filename, content_type)
        except ExtractionError as exc:
            raise IngestionError(str(exc)) from exc

        chunk_size = chunk_size or self.settings.chunk_size
        chunk_overlap = (
            self.settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        )
        self._validate_chunking(chunk_size, chunk_overlap)

        sha256 = hashlib.sha256(data).hexdigest()
        existing = self.db.get_document_by_sha(sha256, owner_token=owner_token)
        if existing:
            # Only a document this session can already see is echoed back. A
            # different session's identical upload is not an error and does
            # not reveal that the other document exists.
            existing["duplicate"] = True
            return existing, True

        document_id = uuid.uuid4().hex
        stored_path = self.settings.resolved_upload_dir / f"{document_id}-{safe_filename(filename)}"
        stored_path.write_bytes(data)
        clean_title = clean_text(title or Path(filename).stem).strip()[:200] or Path(filename).stem
        document = {
            "id": document_id,
            "title": clean_title,
            "filename": Path(filename).name[:200],
            "file_type": file_type,
            "sha256": sha256,
            "size_bytes": len(data),
            "page_count": None,
            "status": "queued",
            "is_demo": 0,
            "owner_token": owner_token,
            "stored_path": str(stored_path),
            "created_at": utc_now(),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "progress": 0,
        }
        try:
            self.db.create_document(document)
        except sqlite3.IntegrityError as exc:
            # A concurrent upload of the same bytes won the race. Do not leave
            # an orphan file or leak the winner's document metadata.
            stored_path.unlink(missing_ok=True)
            existing = self.db.get_document_by_sha(sha256, owner_token=owner_token)
            if existing:
                existing["duplicate"] = True
                return existing, True
            raise IngestionError(
                "This upload collided with another request. Please retry."
            ) from exc
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise
        if sync:
            self.index_document(document_id)
            return self.db.get_document(document_id) or document, False
        return document, False

    def ingest_path(
        self,
        path: Path,
        document_id: str,
        title: str,
        is_demo: bool = True,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        sync: bool = True,
        owner_token: str | None = None,
    ) -> dict[str, Any]:
        data = Path(path).read_bytes()
        sha256 = hashlib.sha256(data).hexdigest()
        existing = self.db.get_document(document_id)
        if existing:
            # A failed demo or seeded document is not terminal: retry it from
            # its stored source file instead of skipping it on every boot.
            if existing.get("status") == "failed":
                self.reindex(document_id, sync=True)
                return self.db.get_document(document_id) or existing
            if existing.get("is_demo") or existing.get("owner_token") == owner_token:
                return existing
            raise IngestionError("Document ID is already in use.")
        by_sha = self.db.get_document_by_sha(sha256, owner_token=owner_token)
        if by_sha:
            return by_sha
        chunk_size = chunk_size or self.settings.chunk_size
        chunk_overlap = self.settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        self._validate_chunking(chunk_size, chunk_overlap)
        document = {
            "id": document_id,
            "title": title,
            "filename": Path(path).name,
            "file_type": detect_file_type(Path(path).name),
            "sha256": sha256,
            "size_bytes": len(data),
            "page_count": None,
            "status": "queued",
            "is_demo": 1 if is_demo else 0,
            "owner_token": owner_token,
            "stored_path": str(Path(path).resolve()),
            "created_at": utc_now(),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "progress": 0,
        }
        self.db.create_document(document)
        if sync:
            self.index_document(document_id)
            return self.db.get_document(document_id) or document
        return document

    # ------------------------------------------------------------------ indexing
    def index_document(self, document_id: str) -> None:
        with self._index_lock:
            document = self.db.get_document(document_id)
            if not document:
                return
            path = Path(document["stored_path"])
            try:
                self.db.update_document(
                    document_id, status="processing", progress=10, error=None
                )
                if not path.exists():
                    raise IngestionError("The stored source file is missing. Delete and re-upload it.")
                data = path.read_bytes()
                extracted = extract_document(data, document["filename"], document["file_type"])
                self.db.update_document(
                    document_id, progress=35, page_count=extracted.page_count
                )
                chunks = chunk_document(
                    extracted,
                    document_id=document_id,
                    title=document["title"],
                    chunk_size=document["chunk_size"] or self.settings.chunk_size,
                    overlap=document["chunk_overlap"]
                    if document["chunk_overlap"] is not None
                    else self.settings.chunk_overlap,
                )
                if not chunks:
                    raise IngestionError("No chunks could be produced from the extracted text.")
                if len(chunks) > self.settings.max_chunks_per_document:
                    raise IngestionError(
                        f"The document produced {len(chunks)} chunks, above the "
                        f"{self.settings.max_chunks_per_document} chunk limit."
                    )
                self.db.update_document(document_id, progress=55)
                embeddings = self.embedder.encode_documents(
                    [chunk.contextual_text for chunk in chunks]
                )
                chunk_rows = [
                    {
                        **chunk.__dict__,
                        "document_id": document_id,
                        "document_title": document["title"],
                    }
                    for chunk in chunks
                ]
                # Publish vectors only after embeddings are ready, then make
                # the SQLite chunks visible. If a step fails, a failed document
                # does not leave its new chunks searchable alongside stale ones.
                self.vector_store.delete_document(document_id)
                self.vector_store.upsert(chunk_rows, embeddings)
                self.db.update_document(document_id, progress=75)
                self.db.replace_chunks(document_id, [chunk.__dict__ for chunk in chunks])
                self.db.update_document(
                    document_id,
                    status="indexed",
                    chunk_count=len(chunks),
                    indexed_at=utc_now(),
                    progress=100,
                    extraction_notes=" ".join(extracted.notes) if extracted.notes else None,
                    error=None,
                )
                self.retriever.rebuild()
            except Exception as exc:
                self.db.update_document(
                    document_id,
                    status="failed",
                    error=str(exc)[:1000],
                    progress=100,
                )
                self.retriever.rebuild()

    def reindex(self, document_id: str, sync: bool = False) -> dict[str, Any]:
        with self._index_lock:
            document = self.db.get_document(document_id)
            if not document:
                raise IngestionError("Document not found.")
            self.vector_store.delete_document(document_id)
            self.db.replace_chunks(document_id, [])
            self.db.update_document(
                document_id, status="queued", progress=0, error=None, chunk_count=0
            )
            if sync:
                self.index_document(document_id)
            self.retriever.rebuild()
            return self.db.get_document(document_id)  # type: ignore[return-value]

    def delete(self, document_id: str) -> bool:
        # Serialize with index_document so a delete cannot interleave with an
        # in-flight upsert and leave orphan vectors or chunks behind.
        with self._index_lock:
            document = self.db.get_document(document_id)
            if not document:
                return False
            try:
                self.vector_store.delete_document(document_id)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Vector delete failed for %s: %s", document_id, exc)
            self.db.delete_document(document_id)
            if not document.get("is_demo") and document.get("stored_path"):
                try:
                    Path(document["stored_path"]).unlink(missing_ok=True)
                except OSError:
                    pass
            self.retriever.rebuild()
            return True

    def keep_path(self, path: Path) -> None:
        """No-op hook used by the app startup seeder."""

    # --------------------------------------------------------------------- gc
    def garbage_collect(self) -> dict[str, int]:
        """Remove expired uploads, orphan chunks, vectors and stored files.

        Chroma and SQLite can drift if a process dies mid-reindex. This is
        deliberately conservative: only non-demo documents older than
        ``upload_ttl_hours`` are removed, and only files with no database row
        and an old mtime are unlinked.
        """
        removed_documents = 0
        now = datetime.now(UTC)
        if self.settings.upload_ttl_hours > 0:
            cutoff = now - timedelta(hours=self.settings.upload_ttl_hours)
            for document in self.db.list_documents():
                if document.get("is_demo"):
                    continue
                created = _parse_iso(document.get("created_at"))
                if created is not None and created < cutoff:
                    if self.delete(document["id"]):
                        removed_documents += 1
        orphan_chunks = self.db.delete_orphan_chunks()
        pruned_vectors = 0
        if self.settings.gc_orphan_vectors:
            valid_ids = {chunk["id"] for chunk in self.db.list_chunks()}
            pruned_vectors = self.vector_store.prune(valid_ids)
        removed_files = self._prune_upload_dir(now)
        if removed_documents or orphan_chunks or pruned_vectors:
            self.retriever.rebuild()
        return {
            "removed_documents": removed_documents,
            "orphan_chunks": orphan_chunks,
            "pruned_vectors": pruned_vectors,
            "removed_files": removed_files,
        }

    def _prune_upload_dir(self, now: datetime) -> int:
        if self.settings.upload_ttl_hours <= 0:
            return 0
        directory = Path(self.settings.resolved_upload_dir)
        if not directory.exists():
            return 0
        known = {
            str(document.get("stored_path"))
            for document in self.db.list_documents()
            if document.get("stored_path")
        }
        cutoff = now - timedelta(hours=self.settings.upload_ttl_hours)
        removed = 0
        for path in directory.iterdir():
            if not path.is_file() or str(path) in known:
                continue
            try:
                modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
            except OSError:
                continue
            if modified < cutoff:
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    continue
        return removed

    # -------------------------------------------------------------------- repair
    def verify_vector_index(self) -> bool:
        chunks = self.db.counts()["chunks"]
        return chunks == self.vector_store.count()

    def rebuild_all(self) -> None:
        chunks = self.db.list_chunks()
        self.retriever.rebuild()
        # Reset even when SQLite has no chunks: otherwise orphaned vectors
        # from a failed/reindexed document survive forever.
        self.vector_store.reset()
        if not chunks:
            return
        documents = {doc["id"]: doc for doc in self.db.list_documents()}
        for start in range(0, len(chunks), 64):
            batch = chunks[start : start + 64]
            vectors = self.embedder.encode_documents(
                [chunk["contextual_text"] for chunk in batch]
            )
            self.vector_store.upsert(
                [
                    {
                        **chunk,
                        "document_title": documents.get(chunk["document_id"], {}).get(
                            "title", ""
                        ),
                    }
                    for chunk in batch
                ],
                vectors,
            )

    def _validate_chunking(self, chunk_size: int, chunk_overlap: int) -> None:
        if not 200 <= chunk_size <= 4000:
            raise IngestionError("CHUNK_SIZE must be between 200 and 4000 characters.")
        if not 0 <= chunk_overlap <= 1000:
            raise IngestionError("CHUNK_OVERLAP must be between 0 and 1000 characters.")
        if chunk_overlap >= chunk_size:
            raise IngestionError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed
