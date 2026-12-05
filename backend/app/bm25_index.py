from __future__ import annotations

import threading
from typing import Any

from .db import Database
from .text_utils import tokenize


class BM25Index:
    """Lexical BM25 index rebuilt from SQLite."""

    def __init__(self):
        self._lock = threading.RLock()
        self._retriever = None
        self._ids: list[str] = []
        self._id_to_row: dict[str, dict[str, Any]] = {}
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def size(self) -> int:
        return len(self._ids)

    def rebuild(self, chunks: list[dict[str, Any]]) -> int:
        with self._lock:
            self._ids = [chunk["id"] for chunk in chunks]
            self._id_to_row = {chunk["id"]: chunk for chunk in chunks}
            if not chunks:
                self._retriever = None
                self._ready = False
                return 0
            try:
                import bm25s

                corpus_tokens = [
                    tokenize(
                        f"{chunk.get('contextual_text', '')} {chunk.get('section', '') or ''}"
                    )
                    for chunk in chunks
                ]
                retriever = bm25s.BM25()
                retriever.index(corpus_tokens, show_progress=False)
                self._retriever = retriever
                self._ready = True
                return len(chunks)
            except Exception:
                self._retriever = None
                self._ready = False
                raise

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        if not self._ready or self._retriever is None or not self._ids:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        with self._lock:
            result = self._retriever.retrieve(
                [query_tokens],
                k=min(max(1, limit), len(self._ids)),
                corpus=self._ids,
                show_progress=False,
            )
        documents = list(result.documents[0]) if len(result.documents) else []
        scores = list(result.scores[0]) if len(result.scores) else []
        pairs = [
            (str(chunk_id), float(score))
            for chunk_id, score in zip(documents, scores)
            if float(score) > 0
        ]
        return pairs

    def get_row(self, chunk_id: str) -> dict[str, Any] | None:
        return self._id_to_row.get(chunk_id)

    def add_rows(self, chunks: list[dict[str, Any]]) -> None:
        # Rebuild is cheap for this corpus size and guarantees consistency.
        existing = list(self._id_to_row.values())
        known = {chunk["id"] for chunk in existing}
        existing.extend(chunk for chunk in chunks if chunk["id"] not in known)
        self.rebuild(existing)
