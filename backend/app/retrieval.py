from __future__ import annotations

import re
import time
from typing import Any

from .bm25_index import BM25Index
from .config import Settings
from .db import Database
from .embeddings import Embedder, Reranker
from .models import RetrievalResult, SearchMode, SearchResponse
from .text_utils import content_tokens, extract_identifiers, lexical_coverage
from .vector_store import VectorStore


class RetrievalError(RuntimeError):
    pass


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25: BM25Index,
        reranker: Reranker,
    ):
        self.settings = settings
        self.db = db
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25 = bm25
        self.reranker = reranker

    def rebuild(self) -> None:
        chunks = self.db.list_chunks()
        self.bm25.rebuild(chunks)

    def search(
        self,
        query: str,
        mode: SearchMode = "hybrid",
        top_k: int | None = None,
        rerank: bool | None = None,
        owner_token: str | None = None,
    ) -> SearchResponse:
        started = time.perf_counter()
        top_k = min(top_k or self.settings.default_top_k, self.settings.max_top_k)
        candidates = max(self.settings.retrieval_candidates, top_k * 4)
        timings: dict[str, float] = {}
        notes: list[str] = []
        documents_by_id = {doc["id"]: doc for doc in self.db.list_documents()}
        # Public demo documents are visible to everyone. Uploads are visible
        # only to the session that created them; unowned rows are legacy
        # imports used by direct backend tests and the evaluation harness.
        if owner_token is None:
            accessible_ids = {
                doc["id"]
                for doc in documents_by_id.values()
                if doc.get("is_demo") or doc.get("owner_token") is None
            }
        else:
            accessible_ids = {
                doc["id"]
                for doc in documents_by_id.values()
                if doc.get("is_demo") or doc.get("owner_token") == owner_token
            }
        documents_by_id = {
            doc_id: doc for doc_id, doc in documents_by_id.items() if doc_id in accessible_ids
        }
        exact_ids = self._exact_matches(query, documents_by_id)

        bm25_pairs: list[tuple[str, float]] = []
        dense_pairs: list[tuple[str, float]] = []
        bm25_ranks: dict[str, int] = {}
        dense_ranks: dict[str, int] = {}
        rrf_scores: dict[str, float] = {}

        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            start = time.perf_counter()
            raw_bm25 = self.bm25.search(query, candidates)
            bm25_pairs = []
            for chunk_id, score in raw_bm25:
                row = self.bm25.get_row(chunk_id)
                if row and row["document_id"] in documents_by_id:
                    bm25_pairs.append((chunk_id, score))
            timings["bm25_ms"] = round((time.perf_counter() - start) * 1000, 2)
            bm25_ranks = {chunk_id: i for i, (chunk_id, _) in enumerate(bm25_pairs, start=1)}

        if mode in ("dense", "hybrid", "hybrid_rerank"):
            start = time.perf_counter()
            try:
                query_embedding = self.embedder.encode_query(query)
                raw_dense = self.vector_store.search(query_embedding, candidates)
            except Exception as exc:
                raise RetrievalError(f"Dense retrieval is unavailable: {exc}") from exc
            dense_rows = {
                row["id"]: row
                for row in self.db.get_chunks_by_ids([cid for cid, _ in raw_dense])
            }
            dense_pairs = [
                (chunk_id, score)
                for chunk_id, score in raw_dense
                if dense_rows.get(chunk_id, {}).get("document_id") in documents_by_id
            ]
            timings["dense_ms"] = round((time.perf_counter() - start) * 1000, 2)
            dense_ranks = {chunk_id: i for i, (chunk_id, _) in enumerate(dense_pairs, start=1)}

        if mode in ("hybrid", "hybrid_rerank"):
            start = time.perf_counter()
            rankings = [[chunk_id for chunk_id, _ in bm25_pairs], [chunk_id for chunk_id, _ in dense_pairs]]
            rrf_scores = reciprocal_rank_fusion(rankings, k=self.settings.rrf_k)
            identifier_only = self._identifier_only(query)
            if exact_ids and identifier_only:
                # A query that is essentially just a code has no useful lexical
                # signal; pin the code's chunks and order the title match first.
                for chunk_id in exact_ids:
                    rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0
                for chunk_id in exact_ids:
                    if chunk_id not in rankings[0]:
                        rankings[0].insert(0, chunk_id)
            timings["fusion_ms"] = round((time.perf_counter() - start) * 1000, 2)
            ordered = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
            candidate_ids = [chunk_id for chunk_id, _ in ordered[:candidates]]
        elif mode == "bm25":
            candidate_ids = [chunk_id for chunk_id, _ in bm25_pairs]
        else:
            candidate_ids = [chunk_id for chunk_id, _ in dense_pairs]

        # Exact identifiers are a signal, not a license to reorder every chunk
        # that merely mentions the product. They strongly win only when the query
        # is just an identifier (for example "TS-999").
        if self._identifier_only(query):
            for chunk_id in reversed(exact_ids):
                if chunk_id not in candidate_ids:
                    candidate_ids.insert(0, chunk_id)
            candidate_ids = list(dict.fromkeys(exact_ids + candidate_ids))[:candidates]

        rows = {row["id"]: row for row in self.db.get_chunks_by_ids(candidate_ids)}
        bm25_map = dict(bm25_pairs)
        dense_map = dict(dense_pairs)

        should_rerank = mode == "hybrid_rerank" or (
            bool(rerank) and mode in ("hybrid", "bm25", "dense")
        )
        rerank_scores: dict[str, float] = {}
        if should_rerank and candidate_ids:
            start = time.perf_counter()
            rerank_candidates = candidate_ids[: self.settings.rerank_candidates]
            # Keep the scored IDs and texts in one aligned list. Filtering
            # texts separately from IDs would shift every later score onto the
            # wrong chunk when a candidate has no SQLite row.
            scored_ids = [cid for cid in rerank_candidates if cid in rows]
            texts = [rows[cid]["contextual_text"] for cid in scored_ids]
            scores = self.reranker.score(query, texts)
            if scores is None or len(scores) != len(texts):
                # Honest fallback: blend normalised ranker signals and lexical coverage.
                notes.append(
                    "Cross-encoder reranker is unavailable on this host; used a deterministic "
                    "hybrid score blend for hybrid_rerank."
                )
                top_rrf = max((rrf_scores.get(cid, 0.0) for cid in scored_ids), default=1.0) or 1.0
                for chunk_id in scored_ids:
                    row = rows[chunk_id]
                    lexical = lexical_coverage(query, row["text"])
                    dense = dense_map.get(chunk_id, 0.0)
                    rerank_scores[chunk_id] = (
                        0.55 * (rrf_scores.get(chunk_id, 0.0) / top_rrf)
                        + 0.25 * lexical
                        + 0.20 * dense
                    )
            else:
                for chunk_id, score in zip(scored_ids, scores, strict=False):
                    rerank_scores[chunk_id] = float(score)
                notes.append("Cross-encoder reranked the top RRF candidates.")
            timings["rerank_ms"] = round((time.perf_counter() - start) * 1000, 2)
            if self._identifier_only(query):
                candidate_ids = sorted(
                    candidate_ids,
                    key=lambda cid: (
                        1 if cid in exact_ids else 0,
                        rerank_scores.get(cid, -1000.0),
                    ),
                    reverse=True,
                )
            else:
                candidate_ids = sorted(
                    candidate_ids,
                    key=lambda cid: rerank_scores.get(cid, -1000.0),
                    reverse=True,
                )

        final_ids = candidate_ids[:top_k]
        results: list[RetrievalResult] = []
        for chunk_id in final_ids:
            row = rows.get(chunk_id) or self.bm25.get_row(chunk_id)
            if not row:
                continue
            document = documents_by_id.get(row["document_id"])
            if not document:
                continue
            if mode == "bm25":
                score = bm25_map.get(chunk_id, 0.0)
            elif mode == "dense":
                score = dense_map.get(chunk_id, 0.0)
            elif should_rerank:
                score = rerank_scores.get(chunk_id, rrf_scores.get(chunk_id, 0.0))
            else:
                score = rrf_scores.get(chunk_id, 0.0)
            results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    document_id=row["document_id"],
                    document_title=document["title"],
                    filename=document["filename"],
                    page=row.get("page"),
                    section=row.get("section"),
                    text=row["text"],
                    contextual_text=row["contextual_text"],
                    score=round(float(score), 6),
                    bm25_score=round(float(bm25_map[chunk_id]), 6) if chunk_id in bm25_map else None,
                    dense_score=round(float(dense_map[chunk_id]), 6) if chunk_id in dense_map else None,
                    rerank_score=round(float(rerank_scores[chunk_id]), 6)
                    if chunk_id in rerank_scores
                    else None,
                    bm25_rank=bm25_ranks.get(chunk_id),
                    dense_rank=dense_ranks.get(chunk_id),
                    rrf_score=round(float(rrf_scores[chunk_id]), 6) if chunk_id in rrf_scores else None,
                    exact_identifier_match=chunk_id in exact_ids,
                    injection_suspected=bool(row.get("injection_suspected")),
                    metadata={
                        "chunk_index": row.get("chunk_index"),
                        "injection_patterns": row.get("injection_patterns"),
                        "token_count": row.get("token_count"),
                    },
                )
            )

        # If an identifier-only search somehow missed a match, add it explicitly.
        present = {result.chunk_id for result in results}
        if self._identifier_only(query):
            for chunk_id in exact_ids:
                if len(results) >= top_k:
                    break
                if chunk_id in present:
                    continue
                row = self.db.get_chunks_by_ids([chunk_id])
                if not row:
                    continue
                row = row[0]
                document = documents_by_id.get(row["document_id"])
                if not document:
                    continue
                results.append(
                    RetrievalResult(
                        chunk_id=chunk_id,
                        document_id=row["document_id"],
                        document_title=document["title"],
                        filename=document["filename"],
                        page=row.get("page"),
                        section=row.get("section"),
                        text=row["text"],
                        contextual_text=row["contextual_text"],
                        score=1.0,
                        bm25_score=bm25_map.get(chunk_id),
                        dense_score=dense_map.get(chunk_id),
                        rerank_score=rerank_scores.get(chunk_id),
                        bm25_rank=bm25_ranks.get(chunk_id),
                        dense_rank=dense_ranks.get(chunk_id),
                        rrf_score=rrf_scores.get(chunk_id),
                        exact_identifier_match=True,
                        injection_suspected=bool(row.get("injection_suspected")),
                        metadata={"chunk_index": row.get("chunk_index")},
                    )
                )
                present.add(chunk_id)

        timings["total_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return SearchResponse(
            query=query,
            mode=mode,
            results=results[:top_k],
            timings_ms=timings,
            total_results=len(results[:top_k]),
            notes=notes,
        )

    def _exact_matches(
        self, query: str, documents: dict[str, dict[str, Any]]
    ) -> list[str]:
        identifiers = extract_identifiers(query)
        if not identifiers:
            return []
        title_hits: list[str] = []
        body_hits: list[str] = []
        for chunk in self.db.list_chunks():
            if chunk["document_id"] not in documents:
                continue
            haystack = chunk["text"].upper()
            if any(identifier in haystack for identifier in identifiers):
                title = documents[chunk["document_id"]].get("title", "").upper()
                if any(identifier in title for identifier in identifiers):
                    title_hits.append(chunk["id"])
                else:
                    body_hits.append(chunk["id"])
        return (title_hits + body_hits)[:40]

    def _identifier_only(self, query: str) -> bool:
        identifiers = extract_identifiers(query)
        if not identifiers:
            return False
        remainder = query
        for identifier in identifiers:
            remainder = re.sub(re.escape(identifier), " ", remainder, flags=re.IGNORECASE)
        return not content_tokens(remainder)

    def context_rows(self, results: list[RetrievalResult]) -> list[dict[str, Any]]:
        ids = [result.chunk_id for result in results]
        return self.db.get_chunks_by_ids(ids)
