from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Any

from .answer import RAGAnswerer
from .chunking import build_chunks
from .config import Settings
from .db import Database, utc_now
from .extract import (
    ExtractionError,
    ScannedPDFError,
    UnsupportedDocumentError,
    document_summary,
    extract_document,
)
from .models import DocumentOut, SearchMode
from .retrieval import RetrievalEngine
from .text_utils import slugify

logger = logging.getLogger(__name__)


class IngestFailure(Exception):
    def __init__(self, message: str, code: str, status_code: int = 422, document: dict | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.document = document


class RAGService:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.ensure_directories()
        self.db = Database(settings.resolved_database_path)
        self.retrieval = RetrievalEngine(settings, self.db)
        self.answerer = RAGAnswerer(settings, self.retrieval)
        self.started_at = time.time()
        self.index_error: str | None = None

    # Startup ------------------------------------------------------------------
    def startup(self) -> None:
        self._recover_stale_documents()
        self.retrieval.refresh_keyword_index()
        if self.settings.demo_seed:
            self.seed_demo_documents()
        self.retrieval.refresh_keyword_index()
        try:
            self.retrieval.ensure_dense_index()
        except Exception as exc:
            self.index_error = str(exc)
            logger.exception("Dense index unavailable at startup: %s", exc)
        logger.info(
            "RAG service ready: %s documents, %s chunks",
            self.db.document_count(),
            self.db.counts()["chunks"],
        )

    def _recover_stale_documents(self) -> None:
        for document in self.db.list_documents():
            if document["status"] == "processing":
                self.db.update_document(
                    document["id"],
                    status="failed",
                    error="Processing was interrupted by a service restart.",
                )

    def seed_demo_documents(self) -> None:
        demo_dir = self.settings.demo_docs_dir
        if not demo_dir.exists():
            logger.warning("Demo document directory does not exist: %s", demo_dir)
            return
        files = sorted(
            path
            for path in demo_dir.iterdir()
            if path.suffix.lower() in {".md", ".markdown", ".txt", ".pdf"}
        )
        for path in files:
            doc_id = slugify(path.stem)
            existing = self.db.get_document(doc_id)
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if existing and existing["sha256"] == digest:
                continue
            if existing:
                logger.info("Demo document changed; replacing %s", doc_id)
                self.db.delete_document(doc_id)
                self.retrieval.vector_store.delete_document(doc_id)
            try:
                self.ingest_bytes(
                    path.name,
                    data,
                    is_demo=True,
                    doc_id=doc_id,
                    chunk_size=self.settings.chunk_size,
                    overlap=self.settings.chunk_overlap,
                )
            except IngestFailure as exc:
                logger.error("Could not seed demo document %s: %s", path.name, exc.message)

    # Ingestion ----------------------------------------------------------------
    def ingest_bytes(
        self,
        filename: str,
        data: bytes,
        *,
        is_demo: bool = False,
        owner_hash: str | None = None,
        doc_id: str | None = None,
        chunk_size: int | None = None,
        overlap: int | None = None,
    ) -> tuple[dict, bool]:
        filename = Path(filename).name
        if not data:
            raise IngestFailure("The uploaded file is empty.", "empty_file", 422)
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(data) > max_bytes:
            raise IngestFailure(
                f"File is larger than the {self.settings.max_upload_mb} MB demo limit.",
                "file_too_large",
                413,
            )
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pdf", ".txt", ".md", ".markdown"}:
            raise IngestFailure(
                "Unsupported file type. Upload a PDF, TXT or Markdown file.",
                "unsupported_file_type",
                415,
            )
        chunk_size = int(chunk_size or self.settings.chunk_size)
        overlap = int(overlap if overlap is not None else self.settings.chunk_overlap)
        chunk_size = max(200, min(chunk_size, 4000))
        overlap = max(0, min(overlap, chunk_size - 1))

        digest = hashlib.sha256(data).hexdigest()
        existing = self.db.get_document_by_sha(digest)
        if existing:
            return existing, True

        doc_id = doc_id or f"{slugify(Path(filename).stem)}-{digest[:8]}"
        if self.db.get_document(doc_id):
            doc_id = f"{doc_id}-{digest[:6]}"
        stored_path = self.settings.resolved_upload_dir / f"{digest[:20]}{suffix}"
        stored_path.write_bytes(data)
        now = utc_now()
        title = self._title_from_bytes(filename, data)
        document = {
            "id": doc_id,
            "title": title,
            "filename": filename,
            "file_type": suffix.removeprefix("."),
            "sha256": digest,
            "size_bytes": len(data),
            "page_count": None,
            "chunk_count": 0,
            "status": "processing",
            "error": None,
            "is_demo": int(is_demo),
            "owner_hash": owner_hash,
            "created_at": now,
            "indexed_at": None,
            "chunk_size": chunk_size,
            "chunk_overlap": overlap,
            "extraction_notes": None,
            "stored_path": str(stored_path),
        }
        self.db.create_document(document)
        self.db.log_event("upload_received", doc_id, f"{filename} ({len(data)} bytes)")

        try:
            extraction = extract_document(stored_path, filename)
        except UnsupportedDocumentError as exc:
            self.db.update_document(doc_id, status="unsupported", error=str(exc))
            raise IngestFailure(
                str(exc), "unsupported_file_type", 415, self.db.get_document(doc_id)
            ) from exc
        except ScannedPDFError as exc:
            self.db.update_document(doc_id, status="needs_ocr", error=str(exc))
            raise IngestFailure(
                str(exc), "scanned_pdf_no_text_layer", 422, self.db.get_document(doc_id)
            ) from exc
        except ExtractionError as exc:
            self.db.update_document(doc_id, status="failed", error=str(exc))
            raise IngestFailure(
                str(exc), "extraction_failed", 422, self.db.get_document(doc_id)
            ) from exc

        if extraction.character_count < 40:
            message = "Almost no extractable text was found in this file."
            self.db.update_document(doc_id, status="failed", error=message)
            raise IngestFailure(
                message, "no_extractable_text", 422, self.db.get_document(doc_id)
            ) from None

        chunks = build_chunks(
            doc_id=doc_id,
            title=title,
            blocks=extraction.blocks,
            filename=filename,
            chunk_size=chunk_size,
            overlap=overlap,
            summary=document_summary(extraction.blocks),
            max_chunks=self.settings.max_chunks_per_document,
        )
        if not chunks:
            message = "The document produced no usable chunks."
            self.db.update_document(doc_id, status="failed", error=message)
            raise IngestFailure(message, "no_chunks", 422, self.db.get_document(doc_id))

        notes = list(extraction.notes)
        if len(chunks) >= self.settings.max_chunks_per_document:
            notes.append(
                f"Chunk limit ({self.settings.max_chunks_per_document}) reached; "
                "the tail of the document was not indexed."
            )
        chunk_rows = []
        for chunk in chunks:
            row = {
                "id": chunk.id,
                "doc_id": chunk.doc_id,
                "chunk_index": chunk.chunk_index,
                "page": chunk.page,
                "section": chunk.section,
                "text": chunk.text,
                "contextual_text": chunk.contextual_text,
                "token_count": chunk.token_count,
                "injection_suspected": chunk.injection_suspected,
                "created_at": utc_now(),
                "document_title": title,
                "filename": filename,
            }
            chunk_rows.append(row)
        self.db.replace_chunks(doc_id, chunk_rows)
        self.db.update_document(
            doc_id,
            status="indexing",
            page_count=extraction.page_count,
            chunk_count=len(chunk_rows),
            extraction_notes=" ".join(notes),
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )

        dense_error = None
        try:
            self.retrieval.index_document(chunk_rows)
        except Exception as exc:
            dense_error = str(exc)
            logger.exception("Dense indexing failed for %s: %s", doc_id, exc)
            self.retrieval.refresh_keyword_index()

        status = "indexed" if not dense_error else "indexed_text_only"
        self.db.update_document(
            doc_id,
            status=status,
            indexed_at=utc_now(),
            error=(f"Dense index failed: {dense_error}" if dense_error else None),
        )
        self.db.log_event(
            "indexed",
            doc_id,
            f"{len(chunk_rows)} chunks; dense={'ok' if not dense_error else 'failed'}",
        )
        return self.db.get_document(doc_id) or document, False

    def reindex_document(self, doc_id: str) -> dict:
        document = self.db.get_document(doc_id)
        if not document:
            raise IngestFailure("Document not found.", "not_found", 404)
        path = Path(document.get("stored_path") or "")
        if not path.exists():
            demo_path = self.settings.demo_docs_dir / document["filename"]
            path = demo_path if demo_path.exists() else path
        if not path.exists():
            self.db.update_document(doc_id, status="failed", error="Stored file is missing.")
            raise IngestFailure("Stored file is missing; cannot re-index.", "stored_file_missing", 410)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        self.db.delete_chunks(doc_id)
        self.retrieval.vector_store.delete_document(doc_id)
        try:
            extraction = extract_document(path, document["filename"])
        except Exception as exc:
            self.db.update_document(doc_id, status="failed", error=str(exc))
            raise IngestFailure(
                str(exc), "extraction_failed", 422, self.db.get_document(doc_id)
            ) from exc
        chunks = build_chunks(
            doc_id=doc_id,
            title=document["title"],
            blocks=extraction.blocks,
            filename=document["filename"],
            chunk_size=document.get("chunk_size") or self.settings.chunk_size,
            overlap=document.get("chunk_overlap") or self.settings.chunk_overlap,
            summary=document_summary(extraction.blocks),
            max_chunks=self.settings.max_chunks_per_document,
        )
        rows = [
            {
                "id": chunk.id,
                "doc_id": doc_id,
                "chunk_index": chunk.chunk_index,
                "page": chunk.page,
                "section": chunk.section,
                "text": chunk.text,
                "contextual_text": chunk.contextual_text,
                "token_count": chunk.token_count,
                "injection_suspected": chunk.injection_suspected,
                "created_at": utc_now(),
                "document_title": document["title"],
                "filename": document["filename"],
            }
            for chunk in chunks
        ]
        self.db.replace_chunks(doc_id, rows)
        self.retrieval.index_document(rows)
        self.db.update_document(
            doc_id,
            status="indexed",
            indexed_at=utc_now(),
            error=None,
            page_count=extraction.page_count,
            sha256=digest,
        )
        self.db.log_event("reindexed", doc_id, f"{len(rows)} chunks")
        return self.db.get_document(doc_id) or document

    def delete_document(
        self, doc_id: str, owner_hash: str | None = None, admin: bool = False
    ) -> dict:
        document = self.db.get_document(doc_id)
        if not document:
            raise IngestFailure("Document not found.", "not_found", 404)
        if document["is_demo"] and not admin:
            raise IngestFailure(
                "The preloaded demo documents are read-only. Upload your own document to test deletion.",
                "demo_document_read_only",
                403,
            )
        if not document["is_demo"] and not admin:
            if not owner_hash or document.get("owner_hash") != owner_hash:
                raise IngestFailure(
                    "Only the browser session that uploaded this document can delete it.",
                    "not_owner",
                    403,
                )
        path = Path(document.get("stored_path") or "")
        if not document["is_demo"] and path.exists():
            try:
                path.unlink()
            except OSError:
                pass
        self.db.delete_document(doc_id)
        self.retrieval.remove_document(doc_id)
        self.db.log_event("deleted", doc_id, document["filename"])
        return {"deleted": True, "document_id": doc_id}

    # Reads --------------------------------------------------------------------
    def list_documents(self) -> list[DocumentOut]:
        return [self._to_document_out(document) for document in self.db.list_documents()]

    def get_document(self, doc_id: str) -> DocumentOut | None:
        document = self.db.get_document(doc_id)
        return self._to_document_out(document) if document else None

    @staticmethod
    def _to_document_out(document: dict) -> DocumentOut:
        payload = {
            key: value
            for key, value in document.items()
            if key in DocumentOut.model_fields
        }
        payload["duplicate"] = False
        return DocumentOut.model_validate(payload)

    def search(
        self, query: str, mode: SearchMode = "hybrid", top_k: int = 5, rerank: bool | None = None
    ):
        return self.retrieval.search(query, mode=mode, top_k=top_k, rerank=rerank)

    def ask(self, question: str, mode: SearchMode = "hybrid", top_k: int = 5, rerank: bool | None = None):
        started = time.perf_counter()
        response = self.answerer.answer(question, mode=mode, top_k=top_k, rerank=rerank)
        self.db.log_query(
            question,
            mode,
            (time.perf_counter() - started) * 1000,
            response.abstained,
        )
        return response

    def stats(self) -> dict:
        counts = self.db.counts()
        return {
            **counts,
            "modes": ["bm25", "dense", "hybrid", "hybrid_rerank"],
            "embedding_model": self.retrieval.embedder.name,
            "llm_provider": self.settings.llm_provider,
            "llm_model": (
                self.settings.llm_model
                if self.settings.llm_provider != "extractive"
                else None
            ),
            "latest_evaluation": self.latest_evaluation(),
        }

    def health(self) -> dict:
        checks: dict[str, Any] = {}
        database_ok = True
        try:
            self.db.document_count()
        except Exception as exc:
            database_ok = False
            checks["database_error"] = str(exc)
        vector_ok = self.retrieval.vector_store.health()
        bm25_ready = self.retrieval.bm25.ready
        llm_configured = self.answerer.llm.configured
        counts = self.db.counts()
        degraded = not (database_ok and bm25_ready and vector_ok and llm_configured)
        status = "ok" if not degraded else "degraded"
        if not database_ok:
            status = "error"
        return {
            "status": status,
            "version": self.settings.app_version,
            "environment": self.settings.app_env,
            "uptime_seconds": round(time.time() - self.started_at, 2),
            "database": database_ok,
            "bm25_ready": bm25_ready,
            "vector_store": vector_ok,
            "embedding_provider": self.settings.embedding_provider,
            "embedding_model": self.retrieval.embedder.name,
            "llm_provider": self.settings.llm_provider,
            "llm_model": self.settings.llm_model if llm_configured else None,
            "llm_configured": llm_configured,
            "documents": counts["documents"],
            "chunks": counts["chunks"],
            "checks": {
                **checks,
                "vector_count": self.retrieval.vector_store.count(),
                "bm25_chunks": self.retrieval.bm25.document_count,
                "embedding_semantic": self.retrieval.embedder.semantic,
                "reranker": self.retrieval.reranker.name if self.retrieval.reranker else None,
                "index_error": self.index_error,
                "dense_error": self.retrieval.last_dense_error,
                "llm_fallback": "extractive answers are used if the provider is unavailable",
            },
        }

    def latest_evaluation(self) -> dict | None:
        path = self.settings.evaluation_results_dir / "latest.json"
        if not path.exists():
            return None
        import json

        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    def evaluation_questions(self, limit: int = 50) -> list[dict]:
        import json

        path = self.settings.evaluation_dataset_path
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text())
            questions = data.get("questions", data)
            return questions[:limit]
        except (json.JSONDecodeError, OSError):
            return []

    # Helpers ------------------------------------------------------------------
    @staticmethod
    def _title_from_bytes(filename: str, data: bytes) -> str:
        if Path(filename).suffix.lower() in {".md", ".markdown"}:
            try:
                text = data.decode("utf-8-sig", errors="ignore")
                for line in text.splitlines():
                    if line.startswith("# "):
                        return line[2:].strip()[:120] or Path(filename).stem
            except Exception:
                pass
        return Path(filename).stem.replace("-", " ").replace("_", " ").title()

    @staticmethod
    def owner_hash(client_id: str | None) -> str | None:
        if not client_id:
            return None
        return hashlib.sha256(f"hybrid-rag::{client_id}".encode()).hexdigest()
