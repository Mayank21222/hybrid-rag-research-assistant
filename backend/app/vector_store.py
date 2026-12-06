from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from .db import Database


class VectorStoreError(RuntimeError):
    pass


class VectorStore:
    """Chroma persistent vector index.

    Embeddings are supplied explicitly by the Embedder so the vector store and
    SQLite always describe the same chunks.
    """

    def __init__(self, directory: Path, collection_name: str = "chunks"):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._lock = threading.RLock()
        self._client = None
        self._collection = None
        self._init()

    def _init(self) -> None:
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=str(self.directory),
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine", "description": "Hybrid RAG chunks"},
            )
        except Exception as exc:  # pragma: no cover - environment failure
            raise VectorStoreError(f"Chroma could not be opened at {self.directory}: {exc}") from exc

    @property
    def ready(self) -> bool:
        try:
            return self._collection is not None
        except Exception:
            return False

    def count(self) -> int:
        try:
            return int(self._collection.count())
        except Exception:
            return 0

    def upsert(self, chunks: list[dict[str, Any]], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        ids = [chunk["id"] for chunk in chunks]
        documents = [chunk["contextual_text"] for chunk in chunks]
        metadatas = [
            {
                "document_id": chunk["document_id"],
                "chunk_index": int(chunk["chunk_index"]),
                "page": int(chunk["page"]) if chunk.get("page") else -1,
                "section": chunk.get("section") or "",
                "title": chunk.get("document_title") or "",
                "injection_suspected": bool(chunk.get("injection_suspected")),
            }
            for chunk in chunks
        ]
        with self._lock:
            try:
                self._collection.upsert(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas,
                    embeddings=[vector.tolist() for vector in embeddings],
                )
            except Exception as exc:
                raise VectorStoreError(f"Vector upsert failed: {exc}") from exc

    def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        with self._lock:
            try:
                for start in range(0, len(ids), 500):
                    self._collection.delete(ids=ids[start : start + 500])
            except Exception as exc:
                raise VectorStoreError(f"Vector delete failed: {exc}") from exc

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            try:
                self._collection.delete(where={"document_id": document_id})
            except Exception as exc:
                raise VectorStoreError(f"Vector delete failed: {exc}") from exc

    def ids(self) -> list[str]:
        with self._lock:
            try:
                result = self._collection.get(include=[])
            except Exception as exc:
                raise VectorStoreError(f"Vector listing failed: {exc}") from exc
        return list(result.get("ids") or [])

    def prune(self, valid_ids: set[str]) -> int:
        """Delete vectors whose chunk row no longer exists in SQLite."""
        stale = [chunk_id for chunk_id in self.ids() if chunk_id not in valid_ids]
        if not stale:
            return 0
        self.delete(stale)
        return len(stale)

    def search(self, embedding: np.ndarray, limit: int) -> list[tuple[str, float]]:
        with self._lock:
            try:
                result = self._collection.query(
                    query_embeddings=[embedding.tolist()],
                    n_results=max(1, limit),
                    include=["distances"],
                )
            except Exception as exc:
                raise VectorStoreError(f"Vector search failed: {exc}") from exc
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        matches: list[tuple[str, float]] = []
        for chunk_id, distance in zip(ids, distances, strict=False):
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            matches.append((chunk_id, similarity))
        return matches

    def reset(self) -> None:
        with self._lock:
            try:
                self._client.delete_collection(self.collection_name)
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine", "description": "Hybrid RAG chunks"},
                )
            except Exception as exc:
                raise VectorStoreError(f"Vector reset failed: {exc}") from exc


def rebuild_vector_store(
    store: VectorStore, db: Database, embedder, batch_size: int = 64
) -> int:
    """Recreate the dense index from SQLite. Used after restarts/repairs."""
    chunks = db.list_chunks()
    if not chunks:
        return 0
    store.reset()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.encode_documents([chunk["contextual_text"] for chunk in batch])
        store.upsert(
            [
                {
                    **chunk,
                    "document_title": db.get_document(chunk["document_id"])["title"]
                    if db.get_document(chunk["document_id"])
                    else "",
                }
                for chunk in batch
            ],
            vectors,
        )
    return len(chunks)
