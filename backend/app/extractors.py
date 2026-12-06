from __future__ import annotations

import io
import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .security import scan_for_injection
from .text_utils import clean_text, normalise_whitespace, tokenize


class ExtractionError(ValueError):
    """Raised when a document cannot be read honestly."""


@dataclass
class ExtractedBlock:
    text: str
    page: int | None = None
    section: str | None = None


@dataclass
class ExtractedDocument:
    blocks: list[ExtractedBlock]
    page_count: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks)


def detect_file_type(filename: str, content_type: str | None = None) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in {".md", ".markdown"}:
        return "markdown"
    if suffix == ".txt":
        return "text"
    raise ExtractionError(
        f"Unsupported file type '{suffix or content_type or 'unknown'}'. Upload PDF, TXT or Markdown."
    )


def extract_document(data: bytes, filename: str, content_type: str | None = None) -> ExtractedDocument:
    file_type = detect_file_type(filename, content_type)
    if file_type == "pdf":
        return _extract_pdf(data, filename)
    text = _decode_text(data)
    if not text.strip():
        raise ExtractionError("The file contains no readable text.")
    if file_type == "markdown":
        return _extract_markdown(text)
    return ExtractedDocument(blocks=[ExtractedBlock(text=text)], page_count=None)


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return clean_text(data.decode(encoding))
        except UnicodeDecodeError:
            continue
    raise ExtractionError("The text encoding could not be decoded as UTF-8, Windows-1252 or Latin-1.")


def _extract_markdown(text: str) -> ExtractedDocument:
    blocks: list[ExtractedBlock] = []
    current_section = "Introduction"
    buffer: list[str] = []
    heading_stack: list[tuple[int, str]] = []

    def flush() -> None:
        nonlocal buffer
        body = "\n".join(buffer).strip()
        if body:
            blocks.append(ExtractedBlock(text=body, section=current_section))
        buffer = []

    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.*)$", line)
        if match:
            flush()
            level = len(match.group(1))
            heading = normalise_whitespace(match.group(2))
            heading_stack = [(lvl, title) for lvl, title in heading_stack if lvl < level]
            heading_stack.append((level, heading))
            current_section = " › ".join(title for _, title in heading_stack)
        else:
            buffer.append(line)
    flush()
    if not blocks:
        raise ExtractionError("The Markdown file has no readable body text.")
    return ExtractedDocument(blocks=blocks, notes=["Markdown headings were used as section metadata."])


def _extract_pdf(data: bytes, filename: str) -> ExtractedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise ExtractionError("PDF support is not installed on this server.") from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ExtractionError(
                    "This PDF is encrypted. Remove the password before uploading it."
                ) from exc
        blocks: list[ExtractedBlock] = []
        total_chars = 0
        empty_pages = 0
        for index, page in enumerate(reader.pages, start=1):
            try:
                text = clean_text(page.extract_text() or "")
            except Exception:
                text = ""
            text = normalise_pdf_text(text)
            if len(text.strip()) < 20:
                empty_pages += 1
                continue
            total_chars += len(text)
            blocks.append(
                ExtractedBlock(
                    text=text,
                    page=index,
                    section=_guess_pdf_section(text, index),
                )
            )
        if total_chars < 40 or not blocks:
            api_key = os.getenv("OCR_SPACE_API_KEY")
            if api_key:
                ocr_blocks, ocr_pages = _ocr_pdf_with_ocrspace(data, api_key)
                if ocr_blocks:
                    notes = [
                        f"Extracted {len(ocr_blocks)} page(s) with OCR.space because the PDF had no text layer."
                    ]
                    return ExtractedDocument(
                        blocks=ocr_blocks, page_count=ocr_pages, notes=notes
                    )
            raise ExtractionError(
                "No extractable text was found. This PDF is probably scanned or image-only. "
                "OCR is not enabled (set OCR_SPACE_API_KEY to enable it), so the document "
                "was not indexed rather than guessed at."
            )
        notes = [f"Extracted {len(blocks)} of {len(reader.pages)} PDF pages with an embedded text layer."]
        if empty_pages:
            notes.append(
                f"{empty_pages} page(s) had no text layer and were skipped; OCR was not applied."
            )
        return ExtractedDocument(blocks=blocks, page_count=len(reader.pages), notes=notes)
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"The PDF could not be parsed: {exc}") from exc


def normalise_pdf_text(text: str) -> str:
    # pypdf frequently emits a hyphen at line breaks and collapses paragraphs.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _ocr_pdf_with_ocrspace(
    data: bytes, api_key: str
) -> tuple[list[ExtractedBlock], int | None]:
    """OCR a scanned PDF through the OCR.space API.

    Returns (blocks, page_count). An empty list means OCR failed or found nothing.
    """
    boundary = "----hybridragocrboundary"
    body_parts: list[bytes] = []
    body_parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\neng\r\n".encode()
    )
    body_parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"isOverlayRequired\"\r\n\r\nfalse\r\n".encode()
    )
    body_parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"document.pdf\"\r\n"
        f"Content-Type: application/pdf\r\n\r\n".encode() + data + b"\r\n"
    )
    body_parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(body_parts)
    request = urllib.request.Request(
        "https://api.ocr.space/parse/image",
        data=body,
        headers={
            "apikey": api_key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read())
    except Exception:
        return [], None
    if not isinstance(payload, dict) or payload.get("IsErroredOnProcessing"):
        return [], None
    results = payload.get("ParsedResults") or []
    blocks: list[ExtractedBlock] = []
    for index, result in enumerate(results, start=1):
        text = normalise_whitespace(clean_text(result.get("ParsedText") or ""))
        if len(text) < 20:
            continue
        blocks.append(
            ExtractedBlock(
                text=text,
                page=index,
                section=f"Page {index}",
            )
        )
    page_count = len(results) if results else None
    return blocks, page_count


def _guess_pdf_section(text: str, page: int) -> str:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if 3 <= len(first_line) <= 80 and (
        first_line.isupper() or first_line[0].isupper() and len(first_line.split()) <= 9
    ):
        return first_line.rstrip(":")
    return f"Page {page}"


@dataclass
class ChunkDraft:
    id: str
    chunk_index: int
    page: int | None
    section: str | None
    text: str
    contextual_text: str
    token_count: int
    injection_suspected: bool
    injection_patterns: str | None
    start_char: int | None = None
    end_char: int | None = None


def chunk_document(
    extracted: ExtractedDocument,
    document_id: str,
    title: str,
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[ChunkDraft]:
    chunks: list[ChunkDraft] = []
    cursor = 0
    for block in extracted.blocks:
        for piece in _split_with_overlap(block.text, chunk_size, overlap):
            chunk_index = len(chunks)
            text = piece.strip()
            if not text:
                continue
            section = block.section
            context_lines = [f"Document: {title}"]
            if section:
                context_lines.append(f"Section: {section}")
            if block.page:
                context_lines.append(f"Page: {block.page}")
            contextual_text = "\n".join(context_lines) + "\n\n" + text
            scan = scan_for_injection(text)
            chunks.append(
                ChunkDraft(
                    id=f"{document_id}::c{chunk_index}",
                    chunk_index=chunk_index,
                    page=block.page,
                    section=section,
                    text=text,
                    contextual_text=contextual_text,
                    token_count=len(tokenize(text)),
                    injection_suspected=scan.suspected,
                    injection_patterns=",".join(scan.labels) if scan.labels else None,
                    start_char=cursor,
                    end_char=cursor + len(text),
                )
            )
            cursor += len(text)
    return chunks


def _split_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            # Prefer a paragraph or sentence boundary in the last 30% of the window.
            window_start = start + int(chunk_size * 0.65)
            candidates = [
                text.rfind("\n\n", window_start, end),
                text.rfind(". ", window_start, end),
                text.rfind("; ", window_start, end),
                text.rfind(" ", window_start, end),
            ]
            boundary = max(candidates)
            if boundary > start:
                end = boundary + (2 if text[boundary : boundary + 2] == "\n\n" else 1)
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap)
        # Do not begin an overlap in the middle of a word when a nearby space exists.
        space = text.find(" ", next_start, min(end, next_start + 40))
        start = space + 1 if space != -1 else next_start
    return pieces
