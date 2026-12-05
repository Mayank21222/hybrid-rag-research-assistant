from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .db import Database
from .models import CitationOut
from .text_utils import normalise_for_match


@dataclass
class CitationCandidate:
    source_id: str
    chunk_id: str
    quote: str


def build_location(title: str, page: int | None, section: str | None, filename: str) -> str:
    parts = [title]
    if page:
        parts.append(f"page {page}")
    if section and section.lower() not in {"introduction", "page 1"}:
        parts.append(section)
    location = " › ".join(parts)
    return f"{location} ({filename})" if filename else location


def verify_citation(
    candidate: CitationCandidate,
    chunk: dict[str, Any] | None,
    document: dict[str, Any] | None,
) -> tuple[CitationOut | None, dict[str, Any] | None]:
    if chunk is None:
        return None, {
            "source_id": candidate.source_id,
            "quote": candidate.quote,
            "reason": "citation points to a chunk that was not retrieved",
        }
    quote = (candidate.quote or "").strip()
    if len(quote) < 8:
        return None, {
            "source_id": candidate.source_id,
            "quote": quote,
            "reason": "quote is too short to verify",
        }
    haystack = normalise_for_match(chunk["text"])
    needle = normalise_for_match(quote)
    if needle not in haystack:
        return None, {
            "source_id": candidate.source_id,
            "quote": quote,
            "reason": "quote is not a verbatim substring of the retrieved chunk",
        }
    title = document["title"] if document else chunk.get("document_title", "Unknown document")
    filename = document["filename"] if document else ""
    page = chunk.get("page")
    section = chunk.get("section")
    return (
        CitationOut(
            index=int(candidate.source_id.lstrip("S")) if candidate.source_id.lstrip("S").isdigit() else 0,
            source_id=candidate.source_id,
            chunk_id=chunk["id"],
            document_id=chunk["document_id"],
            document_title=title,
            filename=filename,
            page=page,
            section=section,
            quote=quote,
            verified=True,
            verification_method="verbatim_substring",
            match_score=1.0,
            location=build_location(title, page, section, filename),
        ),
        None,
    )


def verify_citations(
    candidates: list[CitationCandidate],
    retrieved_ids: list[str],
    db: Database,
) -> tuple[list[CitationOut], list[dict[str, Any]]]:
    allowed = set(retrieved_ids)
    chunks = {chunk["id"]: chunk for chunk in db.get_chunks_by_ids(list(allowed))}
    documents: dict[str, dict[str, Any]] = {}
    verified: list[CitationOut] = []
    failures: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for candidate in candidates:
        if candidate.chunk_id not in allowed:
            failures.append(
                {
                    "source_id": candidate.source_id,
                    "quote": candidate.quote,
                    "reason": "citation source was not in the retrieved context",
                }
            )
            continue
        key = (candidate.chunk_id, normalise_for_match(candidate.quote))
        if key in seen:
            continue
        seen.add(key)
        chunk = chunks.get(candidate.chunk_id)
        if chunk and chunk["document_id"] not in documents:
            doc = db.get_document(chunk["document_id"])
            if doc:
                documents[chunk["document_id"]] = doc
        document = documents.get(chunk["document_id"]) if chunk else None
        citation, failure = verify_citation(candidate, chunk, document)
        if citation:
            citation.index = len(verified) + 1
            verified.append(citation)
        elif failure:
            failures.append(failure)
    return verified, failures
