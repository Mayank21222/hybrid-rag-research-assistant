from __future__ import annotations

from dataclasses import dataclass

from .extract import ExtractedBlock
from .security import is_suspected_injection
from .text_utils import normalise_whitespace, split_sentences, tokenize, truncate


@dataclass
class ChunkDraft:
    id: str
    doc_id: str
    chunk_index: int
    page: int | None
    section: str
    text: str
    contextual_text: str
    token_count: int
    injection_suspected: bool


def _word_windows(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    windows: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        addition = len(word) + (1 if current else 0)
        if current and current_len + addition > chunk_size:
            windows.append(" ".join(current))
            # Keep an overlap window measured in words.
            keep: list[str] = []
            keep_len = 0
            for previous in reversed(current):
                if keep_len + len(previous) + 1 > overlap:
                    break
                keep.insert(0, previous)
                keep_len += len(previous) + 1
            current = keep
            current_len = keep_len
        current.append(word)
        current_len += addition
    if current:
        windows.append(" ".join(current))
    return windows


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Sentence-aware splitter with a character overlap between adjacent chunks."""

    text = normalise_whitespace(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sentences = split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append(normalise_whitespace(" ".join(current)))
        current = []
        current_len = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > chunk_size:
            flush()
            windows = _word_windows(sentence, chunk_size, overlap)
            chunks.extend(windows[:-1])
            if windows:
                current = [windows[-1]]
                current_len = len(windows[-1])
            continue
        addition = len(sentence) + (1 if current else 0)
        if current and current_len + addition > chunk_size:
            previous_chunk = " ".join(current)
            flush()
            # Carry over trailing sentences up to the requested overlap.
            overlap_sentences: list[str] = []
            overlap_len = 0
            for previous in reversed(split_sentences(previous_chunk)):
                if overlap_len + len(previous) + 1 > overlap:
                    break
                overlap_sentences.insert(0, previous)
                overlap_len += len(previous) + 1
            current = overlap_sentences
            current_len = overlap_len
            if current and current_len + addition > chunk_size:
                current = []
                current_len = 0
        current.append(sentence)
        current_len += addition
    flush()

    # Remove accidental duplicates while preserving order.
    deduped: list[str] = []
    for chunk in chunks:
        if chunk and (not deduped or chunk != deduped[-1]):
            deduped.append(chunk)
    return deduped


def build_chunks(
    *,
    doc_id: str,
    title: str,
    blocks: list[ExtractedBlock],
    filename: str,
    chunk_size: int,
    overlap: int,
    summary: str = "",
    max_chunks: int = 2500,
) -> list[ChunkDraft]:
    chunks: list[ChunkDraft] = []
    previous_tail = truncate(summary, 220)
    seen_texts: set[str] = set()

    for block in blocks:
        section = block.section or "Document"
        for piece in split_text(block.text, chunk_size, overlap):
            if not piece.strip():
                continue
            # Duplicate passages inside one document add no retrieval value.
            fingerprint = normalise_whitespace(piece).lower()
            if fingerprint in seen_texts:
                continue
            seen_texts.add(fingerprint)

            location = f"Section: {section}"
            if block.page:
                location = f"Page: {block.page}. {location}"
            context = truncate(previous_tail, 220)
            prefix = (
                f"Document: {title}. {location}. "
                f"Context before this passage: {context or 'start of document'}."
            )
            contextual_text = f"{prefix}\n\n{piece}"
            index = len(chunks)
            if block.page is not None:
                chunk_id = f"{doc_id}:p{block.page}:c{index:04d}"
            else:
                chunk_id = f"{doc_id}:c{index:04d}"
            chunks.append(
                ChunkDraft(
                    id=chunk_id,
                    doc_id=doc_id,
                    chunk_index=index,
                    page=block.page,
                    section=section,
                    text=piece,
                    contextual_text=contextual_text,
                    token_count=len(tokenize(piece)),
                    injection_suspected=is_suspected_injection(piece),
                )
            )
            previous_tail = truncate(piece[-260:], 220)
            if len(chunks) >= max_chunks:
                return chunks
    return chunks
