from __future__ import annotations

import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .demo import DISCLAIMER, EXAMPLE_QUESTIONS
from .extractors import ExtractionError
from .models import (
    AnswerResponse,
    AskRequest,
    ChunkListResponse,
    ChunkOut,
    DemoInfoResponse,
    DocumentListResponse,
    DocumentOut,
    EvaluationResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    StatsResponse,
)
from .retrieval import RetrievalError
from .state import RAGState
from .text_utils import normalise_whitespace

MODE_DESCRIPTIONS = {
    "bm25": "Lexical BM25 only. Strong on exact names, identifiers and rare terms.",
    "dense": "Sentence-Transformer embeddings only. Strong on paraphrases and semantic similarity.",
    "hybrid": "BM25 + dense candidates fused with Reciprocal Rank Fusion (k=60).",
    "hybrid_rerank": "RRF candidates re-scored with a cross-encoder reranker.",
}


def mode_descriptions(settings: Settings) -> dict[str, str]:
    if settings.enable_reranker:
        return MODE_DESCRIPTIONS
    descriptions = dict(MODE_DESCRIPTIONS)
    descriptions["hybrid_rerank"] = (
        "RRF candidates re-scored with a calibrated lexical/semantic blend; "
        "the cross-encoder is disabled on this deployment."
    )
    return descriptions

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "A public hybrid retrieval-augmented generation demo with BM25, dense retrieval, "
            "RRF fusion, optional reranking, contextual chunks and verbatim citation verification."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    origins = settings.allowed_origin_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    rate_windows: dict[str, deque[float]] = defaultdict(deque)
    upload_windows: dict[str, deque[float]] = defaultdict(deque)

    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        path = request.url.path
        if request.method == "POST" and path in {"/api/ask", "/api/search"}:
            client = _client_ip(request)
            now = time.time()
            window = rate_windows[client]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= settings.rate_limit_per_minute:
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Rate limit exceeded for this demo. Please wait a minute and retry.",
                        "code": "rate_limited",
                    },
                )
            window.append(now)
        elif request.method == "POST" and path == "/api/documents/upload":
            client = _client_ip(request)
            now = time.time()
            window = upload_windows[client]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= settings.upload_rate_limit_per_minute:
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Upload rate limit exceeded. Please wait a minute and retry.",
                        "code": "rate_limited",
                    },
                )
            window.append(now)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.exception_handler(ExtractionError)
    async def extraction_error_handler(_: Request, exc: ExtractionError):
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc), "code": "unsupported_document"},
        )

    @app.exception_handler(RetrievalError)
    async def retrieval_error_handler(_: Request, exc: RetrievalError):
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc), "code": "retrieval_unavailable"},
        )

    @app.on_event("startup")
    def startup() -> None:
        app.state.rag = RAGState(settings)

    # ------------------------------------------------------------------ meta
    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health() -> dict[str, Any]:
        return app.state.rag.health()

    @app.get("/api/config", tags=["system"])
    def config() -> dict[str, Any]:
        state: RAGState = app.state.rag
        public = settings.public_config()
        public.update(
            {
                "embedding_model": state.embedder.model_name,
                "llm_ready": state.health()["llm_configured"],
                "answer_mode": "extractive"
                if settings.llm_provider == "extractive"
                else settings.llm_provider,
                "reranker_model": settings.reranker_model,
                "rrf_k": settings.rrf_k,
                "retrieval_candidates": settings.retrieval_candidates,
                "upload_modes": ["pdf", "txt", "md"],
                "notes": state.startup_notes,
            }
        )
        return public

    @app.get("/api/stats", response_model=StatsResponse, tags=["system"])
    def stats() -> dict[str, Any]:
        state: RAGState = app.state.rag
        counts = state.db.counts()
        latest = state.latest_evaluation()
        summary = None
        if latest:
            summary = {
                "generated_at": latest.get("generated_at"),
                "dataset_size": latest.get("dataset_size"),
                "corpus_type": latest.get("corpus_type"),
                "best_mode": latest.get("best_mode"),
                "modes": latest.get("modes", []),
            }
        return {
            **counts,
            "modes": ["bm25", "dense", "hybrid", "hybrid_rerank"],
            "embedding_model": state.embedder.model_name,
            "embedding_provider": settings.embedding_provider,
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model if settings.llm_provider != "extractive" else None,
            "reranker_enabled": settings.enable_reranker,
            "latest_evaluation": summary,
            "recent_queries": state.db.recent_queries(8),
            "limits": {
                "max_upload_mb": settings.max_upload_mb,
                "max_chunk_size": 4000,
                "min_chunk_size": 200,
                "max_documents": "demo quota is best-effort; no login required",
                "rate_limit_per_minute": settings.rate_limit_per_minute,
                "persistence": "SQLite + Chroma on a persistent volume in deployment",
            },
        }

    @app.get("/api/demo", response_model=DemoInfoResponse, tags=["demo"])
    def demo_info() -> dict[str, Any]:
        state: RAGState = app.state.rag
        counts = state.db.counts()
        return {
            "documents": counts["documents"],
            "chunks": counts["chunks"],
            "example_questions": EXAMPLE_QUESTIONS,
            "mode_descriptions": mode_descriptions(settings),
            "disclaimer": DISCLAIMER,
        }

    # --------------------------------------------------------------- documents
    @app.get("/api/documents", response_model=DocumentListResponse, tags=["documents"])
    def list_documents() -> dict[str, Any]:
        state: RAGState = app.state.rag
        documents = [_document_out(doc) for doc in state.db.list_documents()]
        return {"documents": documents, "total": len(documents)}

    @app.post("/api/documents/upload", response_model=DocumentOut, tags=["documents"])
    def upload_document(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        title: str | None = Form(None),
        chunk_size: int | None = Form(None),
        chunk_overlap: int | None = Form(None),
        wait: bool = Form(False),
    ):
        state: RAGState = app.state.rag
        data = file.file.read()
        try:
            document, duplicate = state.ingestion.ingest_upload(
                data=data,
                filename=file.filename or "document",
                content_type=file.content_type,
                title=title,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                sync=wait,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        out = _document_out(document, duplicate=duplicate)
        if not duplicate and not wait and document.get("status") == "queued":
            background_tasks.add_task(state.ingestion.index_document, document["id"])
            return JSONResponse(status_code=202, content=out.model_dump())
        return out

    @app.delete("/api/documents/{document_id}", tags=["documents"])
    def delete_document(document_id: str) -> dict[str, Any]:
        state: RAGState = app.state.rag
        if not state.ingestion.delete(document_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True, "document_id": document_id}

    @app.post("/api/documents/{document_id}/reindex", response_model=DocumentOut, tags=["documents"])
    def reindex_document(
        document_id: str,
        background_tasks: BackgroundTasks,
        wait: bool = False,
    ):
        state: RAGState = app.state.rag
        document = state.db.get_document(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found.")
        if wait:
            state.ingestion.reindex(document_id, sync=True)
        else:
            state.ingestion.reindex(document_id, sync=False)
            background_tasks.add_task(state.ingestion.index_document, document_id)
        return _document_out(state.db.get_document(document_id) or document)

    @app.get(
        "/api/documents/{document_id}/chunks",
        response_model=ChunkListResponse,
        tags=["documents"],
    )
    def document_chunks(document_id: str) -> dict[str, Any]:
        state: RAGState = app.state.rag
        document = state.db.get_document(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found.")
        chunks = state.db.list_chunks(document_id)
        return {
            "document": _document_out(document),
            "chunks": [
                ChunkOut(
                    id=chunk["id"],
                    document_id=chunk["document_id"],
                    document_title=document["title"],
                    chunk_index=chunk["chunk_index"],
                    page=chunk["page"],
                    section=chunk["section"],
                    text=chunk["text"],
                    contextual_text=chunk["contextual_text"],
                    token_count=chunk["token_count"],
                    injection_suspected=bool(chunk["injection_suspected"]),
                )
                for chunk in chunks
            ],
            "total": len(chunks),
        }

    # ----------------------------------------------------------------- search
    @app.post("/api/search", response_model=SearchResponse, tags=["retrieval"])
    def search(payload: SearchRequest) -> SearchResponse:
        state: RAGState = app.state.rag
        try:
            return state.retriever.search(
                payload.query, mode=payload.mode, top_k=payload.top_k, rerank=payload.rerank
            )
        except RetrievalError:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Search failed: {exc}") from exc

    @app.post("/api/ask", response_model=AnswerResponse, tags=["retrieval"])
    def ask(payload: AskRequest) -> AnswerResponse:
        state: RAGState = app.state.rag
        question = normalise_whitespace(payload.prompt)
        if not question:
            raise HTTPException(status_code=422, detail="A question is required.")
        try:
            return state.answerer.ask(
                question, mode=payload.mode, top_k=payload.top_k, rerank=payload.rerank
            )
        except RetrievalError:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Answer generation failed: {exc}") from exc

    # ------------------------------------------------------------- evaluation
    @app.get("/api/evaluation", response_model=EvaluationResponse, tags=["evaluation"])
    def evaluation() -> dict[str, Any]:
        state: RAGState = app.state.rag
        result = state.latest_evaluation()
        if not result:
            return {
                "available": False,
                "corpus_type": "synthetic public demo corpus",
                "notes": [
                    "Run `python -m evaluation.run_evaluation` inside backend/ to generate results."
                ],
            }
        result["available"] = True
        return result

    @app.get("/api/evaluation/dataset", tags=["evaluation"])
    def evaluation_dataset() -> dict[str, Any]:
        import json

        path = Path(settings.evaluation_dataset_path)
        if not path.exists():
            raise HTTPException(status_code=404, detail="Evaluation dataset not found.")
        return json.loads(path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ admin
    @app.post("/api/admin/rebuild", tags=["system"])
    def admin_rebuild(x_admin_token: str | None = Header(default=None)) -> dict[str, Any]:
        state: RAGState = app.state.rag
        if not settings.admin_token or x_admin_token != settings.admin_token:
            raise HTTPException(status_code=403, detail="Admin token missing or invalid.")
        state.ingestion.rebuild_all()
        return {"rebuilt": True, "chunks": state.db.counts()["chunks"]}

    # ------------------------------------------------------------- SPA static
    if STATIC_DIR.exists() and (STATIC_DIR / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="frontend")
    else:
        @app.get("/", include_in_schema=False)
        def root() -> dict[str, Any]:
            return {
                "message": "Hybrid RAG API is running. Build the frontend to serve the UI.",
                "docs": "/docs",
                "health": "/api/health",
            }

    return app


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _document_out(document: dict[str, Any], duplicate: bool = False) -> DocumentOut:
    return DocumentOut(
        id=document["id"],
        title=document["title"],
        filename=document["filename"],
        file_type=document["file_type"],
        sha256=document["sha256"],
        size_bytes=document["size_bytes"],
        page_count=document.get("page_count"),
        chunk_count=document.get("chunk_count") or 0,
        status=document["status"],
        error=document.get("error"),
        is_demo=bool(document.get("is_demo")),
        created_at=document["created_at"],
        indexed_at=document.get("indexed_at"),
        chunk_size=document.get("chunk_size"),
        chunk_overlap=document.get("chunk_overlap"),
        extraction_notes=document.get("extraction_notes"),
        progress=document.get("progress") or 0,
        duplicate=duplicate,
    )


app = create_app()
