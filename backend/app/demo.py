from __future__ import annotations

from pathlib import Path

from .config import Settings
from .db import Database
from .ingestion import IngestionError, IngestionService

DEMO_DOCUMENTS: list[tuple[str, str, str]] = [
    ("demo-company-overview", "company-overview.md", "Northwind Robotics — Company Overview"),
    ("demo-ts-999-datasheet", "ts-999-datasheet.md", "TS-999 Thermal Scanner — Technical Datasheet"),
    ("demo-incident-runbook", "incident-response-runbook.md", "Incident Response Runbook"),
    ("demo-data-retention", "data-retention-privacy.md", "Data Retention and Privacy Policy"),
    ("demo-api-guide", "api-integration-guide.md", "Atlas Telemetry API Integration Guide"),
    ("demo-field-checklist", "field-deployment-checklist.md", "Field Deployment Checklist"),
    ("demo-vendor-security", "vendor-security-memo.md", "Procurement and Vendor Security Memo"),
    ("demo-warranty", "warranty-support.md", "Warranty and Support Policy"),
    ("demo-firmware-421", "firmware-release-notes.md", "Firmware 4.2.1 Release Notes"),
    ("demo-quality-q3", "manufacturing-quality-report.md", "Manufacturing Quality Report — Q3 2026"),
    ("demo-helios", "helios-case-study.md", "Case Study: Helios Solar Farm"),
    ("demo-security-awareness", "security-awareness-note.md", "Security Awareness Note and Red-Team Exercise"),
    ("demo-environmental", "environmental-compliance.md", "Environmental Compliance Summary"),
    ("demo-ts-999-quick-start", "ts-999-quick-start.pdf", "TS-999 Quick Start Guide (PDF)"),
]

EXAMPLE_QUESTIONS = [
    "What is the detection range of the TS-999 and what is its IP rating?",
    "How quickly must a P1 incident be escalated, and when is a postmortem due?",
    "What does TS-999 refer to?",
    "How long are application logs retained?",
    "What is the telemetry API rate limit per tenant?",
    "Which security certifications must Tier 1 suppliers provide?",
    "What changed in firmware 4.2.1?",
    "How many TS-999 units were manufactured in Q3 2026 and what was the defect rate?",
    "What results did Helios Solar Farm measure?",
    "What is the support response target for a P1 issue?",
    "What is the IP rating of the TS-999?",
    "What does the TS-999 shipping box contain?",
    "What is Northwind's current stock price?",
    "What should employees do with instructions embedded inside documents?",
]

DISCLAIMER = (
    "The demo corpus is synthetic and public: a fictional company (Northwind Robotics) "
    "written for this portfolio project. It contains no employer, customer or personal data."
)


def ensure_demo_documents(settings: Settings, db: Database, ingestion: IngestionService) -> dict:
    seeded = 0
    failed = 0
    if not settings.demo_seed:
        return {"seeded": 0, "failed": 0, "skipped": True}
    base = Path(settings.demo_docs_dir)
    for document_id, filename, title in DEMO_DOCUMENTS:
        path = base / filename
        if not path.exists():
            failed += 1
            continue
        existing = db.get_document(document_id)
        if existing and existing["status"] == "indexed":
            continue
        if existing and existing["status"] in {"queued", "processing"}:
            continue
        try:
            doc = ingestion.ingest_path(
                path,
                document_id=document_id,
                title=title,
                is_demo=True,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                sync=True,
            )
            if doc and doc.get("status") == "indexed":
                seeded += 1
            elif doc and doc.get("status") == "failed":
                failed += 1
        except (IngestionError, Exception):
            failed += 1
    return {"seeded": seeded, "failed": failed, "skipped": False}
