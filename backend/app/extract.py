from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from .text_utils import normalise_whitespace, truncate

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,3})[.)]?\s+([A-Z][^\n]{2,80})$")
ALLCAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 &/,'()-]{4,80}$")


class UnsupportedDocumentError(Exception):
    pass


class ScannedPDFError(Exception):
    pass


class ExtractionError(Exception):
    pass


@dataclass
class ExtractedBlock:
    text: str
    page: int | None
    section: str
    order: int


@dataclass
class ExtractionResult:
    blocks: list[ExtractedBlock]
    page_count: int | None
    file_type: str
    notes: list[str] = field(default_factory=list)
    quality: str = "good"
    character_count: int = 0
    scanned_pages: list[int] = field(default_factory=list)


def extract_document(path: Path, filename: str) -> ExtractionResult:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported file type '{suffix or 'unknown'}'. Upload PDF, TXT or Markdown."
        )
    if suffix == ".pdf":
        return _extract_pdf(path)
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")
    if suffix in {".md", ".markdown"}:
        return _extract_markdown(text)
    return _extract_text(text)


def _markdown_sections(text: str) -> list[ExtractedBlock]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    hierarchy: list[tuple[int, str]] = []
    blocks: list[ExtractedBlock] = []
    buffer: list[str] = []
    current_section = "Document"
    order = 0

    def flush() -> None:
        nonlocal buffer, order
        body = "\n".join(buffer).strip()
        if body:
            blocks.append(
                ExtractedBlock(
                    text=body,
                    page=None,
                    section=current_section,
                    order=order,
                )
            )
            order += 1
        buffer = []

    for line in lines:
        heading = HEADING_RE.match(line.strip())
        if heading:
            flush()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            hierarchy = [(lvl, name) for lvl, name in hierarchy if lvl < level]
            hierarchy.append((level, title))
            current_section = " > ".join(name for _, name in hierarchy)
            continue
        buffer.append(line)
    flush()
    return blocks


def _extract_markdown(text: str) -> ExtractionResult:
    blocks = _markdown_sections(text)
    chars = sum(len(block.text) for block in blocks)
    notes = ["Markdown headings preserved as section paths."]
    quality = "good" if chars >= 120 else "low_text"
    if quality != "good":
        notes.append("Very little text was extracted; the document may be empty.")
    return ExtractionResult(
        blocks=blocks or [ExtractedBlock(text=text.strip(), page=None, section="Document", order=0)],
        page_count=None,
        file_type="markdown",
        notes=notes,
        quality=quality,
        character_count=chars,
    )


def _text_sections(text: str) -> list[ExtractedBlock]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[ExtractedBlock] = []
    buffer: list[str] = []
    current_section = "Document"
    order = 0

    def flush() -> None:
        nonlocal buffer, order
        body = "\n".join(buffer).strip()
        if body:
            blocks.append(
                ExtractedBlock(text=body, page=None, section=current_section, order=order)
            )
            order += 1
        buffer = []

    for index, line in enumerate(lines):
        stripped = line.strip()
        next_line = lines[index + 1].strip() if index + 1 < len(lines) else ""
        is_heading = False
        if stripped and len(stripped) <= 90:
            if NUMBERED_HEADING_RE.match(stripped):
                is_heading = True
            elif ALLCAPS_HEADING_RE.match(stripped) and (not next_line or next_line == ""):
                is_heading = True
            elif stripped.endswith(":") and len(stripped.split()) <= 8 and not stripped.startswith("-"):
                is_heading = True
        if is_heading:
            flush()
            current_section = stripped.rstrip(":").strip()
            continue
        buffer.append(line)
    flush()
    return blocks


def _extract_text(text: str) -> ExtractionResult:
    blocks = _text_sections(text)
    chars = sum(len(block.text) for block in blocks)
    notes = ["Plain-text headings inferred from numbered, title-case or colon-terminated lines."]
    quality = "good" if chars >= 120 else "low_text"
    if quality != "good":
        notes.append("Very little text was extracted; the document may be empty.")
    return ExtractionResult(
        blocks=blocks or [ExtractedBlock(text=text.strip(), page=None, section="Document", order=0)],
        page_count=None,
        file_type="text",
        notes=notes,
        quality=quality,
        character_count=chars,
    )


def _page_sections(page_text: str, page_number: int) -> tuple[list[ExtractedBlock], list[str]]:
    lines = page_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[ExtractedBlock] = []
    buffer: list[str] = []
    current_section = f"Page {page_number}"
    order = 0
    headings: list[str] = []

    def flush() -> None:
        nonlocal buffer, order
        body = "\n".join(buffer).strip()
        if body:
            blocks.append(
                ExtractedBlock(
                    text=body,
                    page=page_number,
                    section=current_section,
                    order=order,
                )
            )
            order += 1
        buffer = []

    for stripped in (line.strip() for line in lines):
        heading = HEADING_RE.match(stripped)
        numbered = NUMBERED_HEADING_RE.match(stripped) if len(stripped) <= 90 else None
        if heading:
            flush()
            current_section = f"Page {page_number} > {heading.group(2).strip()}"
            headings.append(heading.group(2).strip())
            continue
        if numbered and len(stripped.split()) <= 12:
            flush()
            current_section = f"Page {page_number} > {numbered.group(1)} {numbered.group(2).strip()}"
            headings.append(f"{numbered.group(1)} {numbered.group(2).strip()}")
            continue
        buffer.append(stripped)
    flush()
    return blocks, headings


def _extract_pdf(path: Path) -> ExtractionResult:
    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # pypdf raises a variety of parsing errors
        raise ExtractionError(f"Could not read PDF: {exc}") from exc
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ExtractionError("PDF is encrypted and cannot be read.") from exc

    blocks: list[ExtractedBlock] = []
    notes: list[str] = []
    scanned_pages: list[int] = []
    order = 0
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = text.strip()
        if len(normalise_whitespace(text)) < 20:
            scanned_pages.append(page_number)
            continue
        page_blocks, _ = _page_sections(text, page_number)
        for block in page_blocks:
            block.order = order
            order += 1
            blocks.append(block)
        if len(normalise_whitespace(text)) < 120:
            notes.append(f"Page {page_number} contains little extractable text.")

    page_count = len(reader.pages)
    chars = sum(len(block.text) for block in blocks)
    if not blocks or chars < 40:
        raise ScannedPDFError(
            "No extractable text layer was found. This looks like a scanned PDF; "
            "OCR is not enabled. Upload a text-based PDF or a TXT/Markdown version."
        )
    if scanned_pages:
        notes.append(
            f"Pages without an extractable text layer: {', '.join(map(str, scanned_pages))}. "
            "Those pages were not indexed (no OCR)."
        )
    quality = "good"
    if chars / max(page_count, 1) < 100:
        quality = "low_text"
    notes.append(f"Text extracted from {page_count} PDF page(s) with pypdf.")
    return ExtractionResult(
        blocks=blocks,
        page_count=page_count,
        file_type="pdf",
        notes=notes,
        quality=quality,
        character_count=chars,
        scanned_pages=scanned_pages,
    )


def document_summary(blocks: list[ExtractedBlock], limit: int = 240) -> str:
    text = " ".join(block.text for block in blocks[:2])
    return truncate(normalise_whitespace(text), limit)
