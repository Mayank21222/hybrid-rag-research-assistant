"""Map each golden-question expected phrase to deterministic chunk IDs.

This makes the evaluation dataset auditable: expected_chunk_ids refer to the
real chunks produced by the demo corpus at the dataset's fixed chunk settings.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.demo import DEMO_DOCUMENTS
from app.extractors import chunk_document, extract_document
from app.text_utils import normalise_for_match

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
DATASET = HERE / "golden_questions.json"
DEMO_DOCS = BACKEND / "data" / "demo_docs"


def main() -> None:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    chunk_size = int(dataset.get("chunk_size", 900))
    overlap = int(dataset.get("chunk_overlap", 150))
    by_filename: dict[str, list[dict]] = {}
    for document_id, filename, title in DEMO_DOCUMENTS:
        path = DEMO_DOCS / filename
        extracted = extract_document(path.read_bytes(), filename)
        chunks = chunk_document(
            extracted, document_id=document_id, title=title, chunk_size=chunk_size, overlap=overlap
        )
        by_filename[filename] = [
            {"id": chunk.id, "text": chunk.text, "normalised": normalise_for_match(chunk.text)}
            for chunk in chunks
        ]

    missing: list[str] = []
    for question in dataset["questions"]:
        chunk_ids: list[str] = []
        for phrase in question.get("expected_phrases", []):
            needle = normalise_for_match(phrase)
            hits = []
            for filename in question.get("expected_documents", []):
                for chunk in by_filename.get(filename, []):
                    if needle in chunk["normalised"]:
                        hits.append(chunk["id"])
            if not hits:
                missing.append(f"{question['id']}: phrase not found: {phrase!r}")
            chunk_ids.extend(hits)
        question["expected_chunk_ids"] = sorted(set(chunk_ids))

    if missing:
        raise SystemExit("Could not map expectations:\n" + "\n".join(missing))
    DATASET.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {DATASET} with {len(dataset['questions'])} questions and real chunk IDs.")
    print(f"Corpus chunks: {sum(len(chunks) for chunks in by_filename.values())}")


if __name__ == "__main__":
    main()
