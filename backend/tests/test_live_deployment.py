"""Optional live-deployment smoke tests.

Run with:
    LIVE_BASE_URL=https://your-app.up.railway.app pytest -m live

These tests are skipped in normal CI because they depend on the public host.
"""
from __future__ import annotations

import os

import httpx
import pytest

pytestmark = pytest.mark.live


def _base() -> str:
    base = os.getenv("LIVE_BASE_URL", "").rstrip("/")
    if not base:
        pytest.skip("LIVE_BASE_URL is not set")
    return base


def test_live_health_and_demo_corpus():
    response = httpx.get(f"{_base()}/api/health", timeout=60)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["chunks"] > 0
    assert body["vector_chunks"] > 0


def test_live_search_and_ask():
    search = httpx.post(
        f"{_base()}/api/search",
        json={"query": "TS-999 detection range", "mode": "hybrid", "top_k": 5},
        timeout=60,
    )
    assert search.status_code == 200
    assert search.json()["results"]
    ask = httpx.post(
        f"{_base()}/api/ask",
        json={"query": "What is the detection range of the TS-999?", "mode": "hybrid", "top_k": 5},
        timeout=120,
    )
    assert ask.status_code == 200
    body = ask.json()
    assert body["answerable"] is True
    assert body["citations"]
    assert all(citation["verified"] for citation in body["citations"])
    assert body["injection_warnings"] is not None
