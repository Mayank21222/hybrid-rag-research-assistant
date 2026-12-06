from __future__ import annotations


def test_request_id_is_echoed_and_generated(client):
    supplied = "client-request-123"
    response = client.get("/api/health", headers={"X-Request-Id": supplied})
    assert response.status_code == 200
    assert response.headers.get("x-request-id") == supplied

    generated = client.get("/api/health").headers.get("x-request-id")
    assert generated and generated != supplied
    assert len(generated) <= 64


def test_health_and_config(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["database"] is True
    config = client.get("/api/config").json()
    assert set(config["modes"]) == {"bm25", "dense", "hybrid", "hybrid_rerank"}


def test_upload_list_search_ask_delete_flow(client):
    response = client.post(
        "/api/documents/upload",
        files={"file": ("ts.txt", b"The TS-999 detection range is 42 metres.", "text/plain")},
        data={"title": "TS-999 Datasheet", "wait": "true"},
    )
    assert response.status_code == 200, response.text
    document = response.json()
    assert document["status"] == "indexed"
    assert document["chunk_count"] >= 1

    listed = client.get("/api/documents").json()
    assert listed["total"] == 1
    assert listed["documents"][0]["title"] == "TS-999 Datasheet"

    chunks = client.get(f"/api/documents/{document['id']}/chunks").json()
    assert chunks["total"] >= 1
    assert chunks["chunks"][0]["document_title"] == "TS-999 Datasheet"

    search = client.post(
        "/api/search", json={"query": "detection range", "mode": "hybrid", "top_k": 5}
    )
    assert search.status_code == 200
    assert search.json()["results"][0]["chunk_id"].startswith(document["id"])

    ask = client.post(
        "/api/ask", json={"query": "What is the detection range?", "mode": "hybrid", "top_k": 5}
    )
    assert ask.status_code == 200, ask.text
    answer = ask.json()
    assert answer["answerable"] is True
    assert answer["citations"]
    assert answer["citations"][0]["verified"] is True

    deleted = client.delete(f"/api/documents/{document['id']}")
    assert deleted.status_code == 200
    assert client.get("/api/documents").json()["total"] == 0


def test_duplicate_upload_is_reported(client):
    payload = b"Duplicate corpus text about a warranty."
    first = client.post(
        "/api/documents/upload",
        files={"file": ("a.txt", payload, "text/plain")},
        data={"wait": "true"},
    )
    second = client.post(
        "/api/documents/upload",
        files={"file": ("b.txt", payload, "text/plain")},
        data={"wait": "true"},
    )
    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["id"] == first.json()["id"]


def test_reindex_and_not_found_errors(client):
    upload = client.post(
        "/api/documents/upload",
        files={"file": ("doc.txt", b"Some text for reindexing.", "text/plain")},
        data={"wait": "true"},
    ).json()
    reindexed = client.post(f"/api/documents/{upload['id']}/reindex?wait=true")
    assert reindexed.status_code == 200
    assert reindexed.json()["status"] == "indexed"
    assert client.delete("/api/documents/does-not-exist").status_code == 404
    assert client.get("/api/documents/does-not-exist/chunks").status_code == 404


def test_unsupported_upload_and_validation_errors(client):
    response = client.post(
        "/api/documents/upload",
        files={"file": ("bad.docx", b"not supported", "application/octet-stream")},
        data={"wait": "true"},
    )
    assert response.status_code == 400
    assert response.json()["detail"]
    invalid = client.post("/api/search", json={"query": "", "mode": "hybrid", "top_k": 0})
    assert invalid.status_code == 422


def test_evaluation_endpoint_returns_honest_not_available_or_results(client):
    response = client.get("/api/evaluation")
    assert response.status_code == 200
    body = response.json()
    assert body["corpus_type"]
    assert "available" in body


def test_abstention_over_http(client):
    client.post(
        "/api/documents/upload",
        files={"file": ("doc.txt", b"The TS-999 weighs 2.4 kilograms.", "text/plain")},
        data={"wait": "true"},
    )
    response = client.post(
        "/api/ask",
        json={"query": "Who won the 2026 FIFA World Cup?", "mode": "hybrid", "top_k": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is True
    assert body["answer_kind"] == "abstention"


def test_uploads_are_private_to_the_session(client, app):
    from fastapi.testclient import TestClient

    upload = client.post(
        "/api/documents/upload",
        files={"file": ("private.txt", b"Private session corpus text.", "text/plain")},
        data={"title": "Private Session Note", "wait": "true"},
    )
    assert upload.status_code == 200, upload.text
    document = upload.json()

    assert client.get("/api/documents").json()["total"] == 1
    other = TestClient(app)
    assert other.get("/api/documents").json()["total"] == 0
    assert other.get(f"/api/documents/{document['id']}/chunks").status_code == 404
    assert other.delete(f"/api/documents/{document['id']}").status_code == 404
    assert other.post(f"/api/documents/{document['id']}/reindex?wait=true").status_code == 404


def test_stats_does_not_expose_other_queries(client):
    body = client.get("/api/stats").json()
    assert "recent_queries" not in body


def test_ask_accepts_question_without_query(client):
    client.post(
        "/api/documents/upload",
        files={"file": ("range.txt", b"The TS-999 detection range is 42 metres.", "text/plain")},
        data={"wait": "true"},
    )
    response = client.post("/api/ask", json={"question": "What is the detection range?"})
    assert response.status_code == 200, response.text
    assert response.json()["answerable"] is True


def test_founded_paraphrase_is_answerable(client):
    client.post(
        "/api/documents/upload",
        files={
            "file": (
                "company.txt",
                b"Northwind Robotics was founded in 2018 in Portland, Oregon.",
                "text/plain",
            )
        },
        data={"wait": "true"},
    )
    response = client.post("/api/ask", json={"query": "When was Northwind Robotics founded?"})
    assert response.status_code == 200, response.text
    assert response.json()["answerable"] is True


def test_improve_question_is_not_forced_to_percentage(client):
    client.post(
        "/api/documents/upload",
        files={
            "file": (
                "security.txt",
                b"All employees complete security awareness training annually.",
                "text/plain",
            )
        },
        data={"wait": "true"},
    )
    response = client.post("/api/ask", json={"query": "How can we improve security awareness?"})
    assert response.status_code == 200, response.text
    assert response.json()["answerable"] is True


def test_stats_are_scoped_to_the_session(client):
    owner = {"X-Session-Id": "a" * 24}
    other = {"X-Session-Id": "b" * 24}
    client.post(
        "/api/documents/upload",
        headers=owner,
        files={"file": ("owned.txt", b"Session scoped corpus text.", "text/plain")},
        data={"wait": "true"},
    )
    assert client.get("/api/stats", headers=owner).json()["documents"] == 1
    assert client.get("/api/stats", headers=other).json()["documents"] == 0


def test_persistence_across_state_restart(settings):
    from app.state import RAGState

    first = RAGState(settings)
    document, _ = first.ingestion.ingest_upload(
        b"The Atlas API rate limit is 600 requests per minute.",
        "api.txt",
        "text/plain",
        title="API Guide",
        sync=True,
    )
    del first
    second = RAGState(settings)
    assert second.db.get_document(document["id"])["status"] == "indexed"
    assert second.db.counts()["chunks"] >= 1
    result = second.retriever.search("Atlas API rate limit", mode="hybrid", top_k=3)
    assert result.results
    assert result.results[0].document_title == "API Guide"
