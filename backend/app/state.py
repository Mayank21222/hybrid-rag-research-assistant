from __future__ import annotations

import json
import threading
import time
import urllib.request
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
        self.gc_result: dict[str, int] = {}
        # Serialises snapshot writes from concurrent uploads.
        self._snapshot_lock = threading.Lock()
        self._restore_snapshot_if_empty()
        self._restore_remote_snapshot_if_empty()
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
        self._recover_interrupted_documents()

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
        if self.vector_store.count() != counts["chunks"]:
            self.startup_notes.append(
                "Dense index count did not match SQLite; rebuilding vectors from stored chunks."
            )
            try:
                self.ingestion.rebuild_all()
            except Exception as exc:
                self.startup_notes.append(f"Vector rebuild failed: {exc}")
        self.retriever.rebuild()
        try:
            self.gc_result = self.ingestion.garbage_collect()
        except Exception as exc:
            self.startup_notes.append(f"Startup garbage collection failed: {exc}")
        else:
            if any(self.gc_result.values()):
                self.startup_notes.append(
                    "Garbage collection removed "
                    f"{self.gc_result['removed_documents']} expired document(s), "
                    f"{self.gc_result['orphan_chunks']} orphan chunk(s), "
                    f"{self.gc_result['pruned_vectors']} stale vector(s) and "
                    f"{self.gc_result['removed_files']} orphan file(s)."
                )

    def _restore_snapshot_if_empty(self) -> None:
        """Restore a JSON snapshot into an empty database.

        On a host with a mounted volume this makes a redeploy recover the
        corpus. On ephemeral storage the file is only useful for a restart of
        the same instance, which is still better than losing queued uploads.
        """
        path = self.settings.snapshot_path
        if not path:
            return
        path = Path(path)
        if not path.exists():
            return
        try:
            if self.db.counts()["documents"] > 0:
                return
            payload = json.loads(path.read_text(encoding="utf-8"))
            result = self.import_snapshot(payload, rebuild=False)
            self.startup_notes.append(
                f"Restored {result['documents']} document(s) and "
                f"{result['chunks']} chunk(s) from {path}."
            )
        except Exception as exc:
            self.startup_notes.append(f"Snapshot restore failed: {exc}")

    def _upstash_configured(self) -> bool:
        return bool(
            self.settings.upstash_redis_rest_url
            and self.settings.upstash_redis_rest_token
        )

    def _remote_snapshot_url(self, command: str) -> str:
        return f"{self.settings.upstash_redis_rest_url.rstrip('/')}/{command}"

    def _remote_snapshot_get(self) -> dict | None:
        if not self._upstash_configured():
            return None
        request = urllib.request.Request(
            self._remote_snapshot_url("get/hybrid-rag:snapshot"),
            headers={
                "Authorization": f"Bearer {self.settings.upstash_redis_rest_token}"
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read())
            value = payload.get("result") if isinstance(payload, dict) else None
            if not value:
                return None
            return json.loads(value)
        except Exception:
            return None

    def _remote_snapshot_set(self, snapshot: dict) -> None:
        if not self._upstash_configured():
            return
        body = json.dumps(
            [["SET", "hybrid-rag:snapshot", json.dumps(snapshot, ensure_ascii=False)]]
        ).encode("utf-8")
        request = urllib.request.Request(
            self._remote_snapshot_url("pipeline"),
            data=body,
            headers={
                "Authorization": f"Bearer {self.settings.upstash_redis_rest_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=10):
                pass
        except Exception as exc:
            self.startup_notes.append(f"Remote snapshot save failed: {exc}")

    def _restore_remote_snapshot_if_empty(self) -> None:
        if not self._upstash_configured():
            return
        if self.db.counts()["documents"] > 0:
            return
        payload = self._remote_snapshot_get()
        if not payload:
            return
        try:
            result = self.import_snapshot(payload, rebuild=False)
            self.startup_notes.append(
                f"Restored {result['documents']} document(s) from the remote snapshot."
            )
        except Exception as exc:
            self.startup_notes.append(f"Remote snapshot restore failed: {exc}")

    def autosave_snapshot(self) -> None:
        """Keep ``SNAPSHOT_PATH`` and the remote snapshot current.

        Restore only reads them when the database is empty, so without this a
        host with a mounted volume or a shared store still lost every upload
        on restart unless the operator remembered to export first. Writes the
        whole corpus (documents plus chunks, no vectors); a failure is recorded
        in the startup notes instead of failing the request that triggered it.
        """
        if not self.settings.snapshot_path and not self._upstash_configured():
            return
        try:
            with self._snapshot_lock:
                snapshot = self.export_snapshot(
                    write_to_disk=bool(self.settings.snapshot_path)
                )
                self._remote_snapshot_set(snapshot)
        except Exception as exc:
            self.startup_notes.append(f"Snapshot autosave failed: {exc}")

    def export_snapshot(self, write_to_disk: bool = True) -> dict:
        snapshot = self.db.export_snapshot()
        if write_to_disk and self.settings.snapshot_path:
            path = Path(self.settings.snapshot_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(snapshot, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            snapshot["written_to"] = str(path)
        return snapshot

    def import_snapshot(self, payload: dict, rebuild: bool = True) -> dict:
        result = self.db.import_snapshot(payload)
        if rebuild:
            self.ingestion.rebuild_all()
            # An import replaces every row, so a snapshot taken without the
            # public demo documents would otherwise hide the demo until the
            # next process start.
            if self.settings.demo_seed:
                seeded = ensure_demo_documents(self.settings, self.db, self.ingestion)
                if seeded.get("seeded"):
                    result["demo_documents_seeded"] = seeded["seeded"]
            self.retriever.rebuild()
        return result

    def _recover_interrupted_documents(self) -> None:
        """Retry documents left queued or processing by a dead process."""
        stale = [
            doc
            for doc in self.db.list_documents()
            if doc.get("status") in {"queued", "processing"}
        ]
        if not stale:
            return
        recovered = 0
        failed = 0
        for doc in stale:
            self.db.update_document(
                doc["id"], status="queued", progress=0, error=None
            )
            self.ingestion.index_document(doc["id"])
            refreshed = self.db.get_document(doc["id"])
            if refreshed and refreshed.get("status") == "indexed":
                recovered += 1
            elif refreshed and refreshed.get("status") == "failed":
                failed += 1
        if recovered:
            self.startup_notes.append(
                f"Recovered {recovered} interrupted document(s) from a previous instance."
            )
        if failed:
            self.startup_notes.append(
                f"{failed} interrupted document(s) could not be recovered; see document status."
            )

    def uptime_seconds(self) -> float:
        return round(time.time() - self.started_at, 2)

    def health(self) -> dict:
        empty_counts = {
            "documents": 0,
            "indexed_documents": 0,
            "failed_documents": 0,
            "chunks": 0,
            "demo_documents": 0,
            "total_bytes": 0,
        }
        try:
            counts = self.db.counts()
            database_ok = True
        except Exception:
            counts = empty_counts
            database_ok = False
        try:
            vector_chunks = self.vector_store.count()
            vector_store_ok = self.vector_store.ready
        except Exception:
            vector_chunks = 0
            vector_store_ok = False
        bm25_ready = self.bm25.ready
        vector_ok = database_ok and vector_chunks == counts["chunks"]
        checks = {
            "database": database_ok,
            "bm25": bm25_ready,
            "vector_store": vector_store_ok,
            "vector_count_matches_sqlite": vector_ok,
            "demo_corpus_indexed": counts["demo_documents"] > 0,
            "startup_notes": self.startup_notes,
        }
        if not database_ok or not vector_store_ok:
            status = "error"
        elif not bm25_ready or not vector_ok:
            status = "degraded"
        else:
            status = "ok"
        llm_configured = self.settings.llm_configured
        return {
            "status": status,
            "version": self.settings.app_version,
            "environment": self.settings.app_env,
            "uptime_seconds": self.uptime_seconds(),
            "database": database_ok,
            "bm25_ready": bm25_ready,
            "vector_store": vector_store_ok,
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
        """Return the committed evaluation, re-reading only when the file changes.

        ``/api/stats`` includes this summary and the frontend polls stats while
        an upload indexes, so parsing the JSON on every request was avoidable
        disk work. The mtime and size form the cache key, which also picks up a
        regenerated run without a restart.
        """
        path = Path(self.settings.evaluation_results_dir) / "latest.json"
        try:
            stat = path.stat()
        except OSError:
            return None
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        cached = getattr(self, "_evaluation_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        self._evaluation_cache = (key, payload)
        return payload
