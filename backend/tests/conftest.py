from __future__ import annotations

import io
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from app.config import Settings
from app.state import RAGState


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        demo_seed=False,
        embedding_provider="hashing",
        enable_reranker=False,
        answerability_min_overlap=0.18,
        answerability_min_dense=0.28,
        rate_limit_per_minute=10000,
        upload_rate_limit_per_minute=10000,
        app_env="test",
    )


@pytest.fixture()
def state(settings: Settings) -> RAGState:
    return RAGState(settings)


@pytest.fixture()
def client(settings: Settings):
    from fastapi.testclient import TestClient
    from app.main import create_app

    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def write_pdf(path: Path, pages: list[str]) -> Path:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    for text in pages:
        if text:
            pdf.drawString(72, 760, text)
        pdf.showPage()
    pdf.save()
    path.write_bytes(buffer.getvalue())
    return path


def make_text_pdf(text: str) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    for line in text.splitlines():
        pdf.drawString(72, 760, line)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def sample_docs(state: RAGState) -> list[dict]:
    docs = [
        (
            "TS-999 Datasheet",
            "ts.txt",
            "The TS-999 thermal scanner has a detection range of 42 metres. "
            "It weighs 2.4 kilograms and has an IP67 rating. The battery lasts 18 hours.",
        ),
        (
            "Incident Runbook",
            "incident.md",
            "# Incident Runbook\n\n"
            "## Escalation\n\nA P1 incident must be escalated within 15 minutes. "
            "A postmortem is due within 5 business days of resolution.",
        ),
        (
            "Warranty",
            "warranty.txt",
            "The standard hardware warranty is 24 months. An RMA is issued within "
            "10 business days of an approved claim.",
        ),
    ]
    created = []
    for title, filename, text in docs:
        document, _ = state.ingestion.ingest_upload(
            text.encode(), filename, "text/plain", title=title, sync=True
        )
        created.append(document)
    return created
