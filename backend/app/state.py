from __future__ import annotations

import time
from pathlib import Path

from .bm25_index import BM25Index
from .config import Settings
from .db import Database
from .demo import ensure_demo_documents
from .embeddings import Embedder, Reranker
from .generation import AnswerGenerator
from .ingestion import IngestionService
from .retrieval import Retriever
from .vector_store import VectorStore


class RAGState:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.started_at = time.time()
        settings.ensure_directories()
        self.db = Database(settings.resolved_database_path)
        self.db.init_schema()
        self.embedder = Embedder(settings)
        self.vector_store = VectorStore(settings.resolved_chroma_dir)
        self.bm25 = BM25Index()
        self.reranker = Reranker(settings)
        self.retriever = Retriever(
            settings,
            self.db,
            self.embedder,
            self.vector_store,
            self.bm25,
            self.reranker,
        )
        self.ingestion = IngestionService(
            settings,
            self.db,
            self.embedder,
            self.vector_store,
            self.bm25,
            self.retriever,
        )
        self.answerer = AnswerGenerator(settings, self.db, self.retriever)
        self.startup_notes: list[str] = []
        self._prepare()

    def _prepare(self) -> None:
        counts = self.db.counts()
        signature = f"{self.settings.embedding_provider}:{self.embedder.model_name}"
        previous = self.db.meta_get("embedding_signature")
        if previous and previous != signature and counts["chunks"] > 0:
            self.startup_notes.append(
                "Embedding configuration changed; the dense index was rebuilt from stored chunks."
            )
            self.vector_store.reset()
            self.ingestion.rebuild_all()
        self.db.meta_set("embedding_signature", signature)
        self.retriever.rebuild()

        if self.settings.demo_seed:
            seeded = ensure_demo_documents(self.settings, self.db, self.ingestion)
            if seeded.get("seeded"):
                self.startup_notes.append(
                    f"Seeded {seeded['seeded']} synthetic demo document(s) into the public collection."
                )
            if seeded.get("failed"):
                self.startup_notes.append(
                    f"{seeded['failed']} demo document(s) could not be indexed; see document status."
                )

        counts = self.db.counts()
        if counts["chunks"] and self.vector_store.count() != counts["chunks"]:
            self.startup_notes.append(
                "Dense index count did not match SQLite; rebuilding vectors from stored chunks."
            )
            try:
                self.ingestion.rebuild_all()
            except Exception as exc:
                self.startup_notes.append(f"Vector rebuild failed: {exc}")
        self.retriever.rebuild()

    def uptime_seconds(self) -> float:
        return round(time.time() - self.started_at, 2)

    def health(self) -> dict:
        counts = self.db.counts()
        vector_chunks = self.vector_store.count()
        database_ok = counts["documents"] >= 0
        bm25_ready = self.bm25.ready
        vector_ok = vector_chunks == counts["chunks"] or counts["chunks"] == 0
        checks = {
            "database": database_ok,
            "bm25": bm25_ready,
            "vector_store": self.vector_store.ready,
            "vector_count_matches_sqlite": vector_ok,
            "demo_corpus_indexed": counts["demo_documents"] > 0,
            "startup_notes": self.startup_notes,
        }
        if not database_ok or not self.vector_store.ready:
            status = "error"
        elif not bm25_ready or not vector_ok:
            status = "degraded"
        else:
            status = "ok"
        llm_configured = self.settings.llm_provider != "extractive" and bool(
            self.settings.llm_api_key or self.settings.llm_provider == "ollama"
        )
        return {
            "status": status,
            "version": self.settings.app_version,
            "environment": self.settings.app_env,
            "uptime_seconds": self.uptime_seconds(),
            "database": database_ok,
            "bm25_ready": bm25_ready,
            "vector_store": self.vector_store.ready,
            "embedding_provider": self.settings.embedding_provider,
            "embedding_model": self.embedder.model_name,
            "llm_provider": self.settings.llm_provider,
            "llm_model": self.settings.llm_model
            if self.settings.llm_provider != "extractive"
            else None,
            "llm_configured": llm_configured,
            "documents": counts["documents"],
            "chunks": counts["chunks"],
            "vector_chunks": vector_chunks,
            "checks": checks,
        }

    def latest_evaluation(self) -> dict | None:
        import json

        path = Path(self.settings.evaluation_results_dir) / "latest.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
