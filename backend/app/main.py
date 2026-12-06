from __future__ import annotations

import hmac
import ipaddress
import logging
import re
import secrets
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .demo import DISCLAIMER, EXAMPLE_QUESTIONS
from .extractors import ExtractionError
from .ingestion import IngestionError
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
from .rate_limit import build_rate_limiter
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
SESSION_COOKIE = "rag_session"
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{20,100}$")
logger = logging.getLogger(__name__)


def _session_id(request: Request) -> str:
    supplied = (
        request.headers.get("x-session-id")
        or request.cookies.get(SESSION_COOKIE)
        or ""
    ).strip()
    if SESSION_RE.fullmatch(supplied):
        return supplied
    return secrets.token_urlsafe(24)


def _is_admin(request: Request, settings: Settings) -> bool:
    supplied = request.headers.get("x-admin-token") or ""
    return bool(
        settings.admin_token
        and supplied
        and hmac.compare_digest(supplied, settings.admin_token)
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO)
    )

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
    # Compress JSON/text responses above 1 KB. Static assets are already
    # served with immutable cache headers; compression only helps the API.
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        """Attach a correlation id to every request and echo it back.

        Clients can send ``X-Request-Id`` to stitch logs together; otherwise
        the server mints one. The value is stored on ``request.state`` so
        handlers and error responses can include it.
        """
        supplied = (request.headers.get("x-request-id") or "").strip()
        rid = supplied if supplied and len(supplied) <= 64 else uuid.uuid4().hex
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["X-Request-Id"] = rid
        return response

    rate_limiter = build_rate_limiter(
        settings, settings.rate_limit_per_minute, "ask"
    )
    upload_limiter = build_rate_limiter(
        settings, settings.upload_rate_limit_per_minute, "upload"
    )

    def too_many(detail: str) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={"detail": detail, "code": "rate_limited"},
            headers={"Retry-After": "60"},
        )

    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        path = request.url.path.rstrip("/") or "/"
        client = _client_ip(request)
        now = time.time()
        limiter = None
        if request.method == "POST" and path in {"/api/ask", "/api/search"}:
            limiter = rate_limiter
            if not limiter.allow(client, now):
                return too_many(
                    "Rate limit exceeded for this demo. Please wait a minute and retry."
                )
        elif request.method == "POST" and path == "/api/documents/upload":
            limiter = upload_limiter
            if not limiter.allow(client, now):
                return too_many(
                    "Upload rate limit exceeded. Please wait a minute and retry."
                )
        elif request.method == "POST" and path.endswith("/reindex"):
            limiter = upload_limiter
            if not limiter.allow(client, now):
                return too_many(
                    "Re-index rate limit exceeded. Please wait a minute and retry."
                )
        elif request.method == "DELETE" and path.startswith("/api/documents/"):
            limiter = upload_limiter
            if not limiter.allow(client, now):
                return too_many(
                    "Delete rate limit exceeded. Please wait a minute and retry."
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if limiter is not None:
            response.headers["X-RateLimit-Backend"] = limiter.backend
        return response

    @app.middleware("http")
    async def session_context(request: Request, call_next):
        session = _session_id(request)
        request.state.session_id = session
        response = await call_next(request)
        if request.url.path.startswith("/api") and request.cookies.get(
            SESSION_COOKIE
        ) != session:
            secure = request.url.scheme == "https" or request.headers.get(
                "x-forwarded-proto"
            ) == "https"
            response.set_cookie(
                SESSION_COOKIE,
                session,
                max_age=60 * 60 * 24 * 30,
                httponly=True,
                samesite="lax",
                secure=secure,
                path="/",
            )
        return response

    @app.middleware("http")
    async def cache_policy(request: Request, call_next):
        """Make the shell and its hashed assets cacheable at Vercel's edge.

        Without this the function serves every asset with the default
        ``max-age=0, must-revalidate``, so a page load waits on the Python
        function (and its cold start) before anything can paint. Session-scoped
        API responses are explicitly private so the edge can never replay one
        visitor's corpus counts to another.
        """
        response = await call_next(request)
        path = request.url.path
        if response.status_code >= 400:
            return response
        if path.startswith("/assets/"):
            # Content-hashed filenames: safe to cache for a year, no revalidation.
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
            response.headers["Vercel-CDN-Cache-Control"] = (
                "public, max-age=31536000, immutable"
            )
        elif path == "/" or path.endswith(".html"):
            # Always revalidate the shell in the browser, but serve it from the
            # edge between deploys so a cold function does not block first paint.
            response.headers["Cache-Control"] = "public, max-age=0, must-revalidate"
            response.headers["Vercel-CDN-Cache-Control"] = (
                "public, s-maxage=60, stale-while-revalidate=300"
            )
        elif path.startswith("/api/"):
            # Health, stats, demo, documents, search, ask and the admin routes
            # all depend on the caller or on live state. They also carry the
            # session cookie, so the edge must never replay one response to
            # another visitor.
            response.headers["Cache-Control"] = "private, no-store"
        return response

    @app.exception_handler(ExtractionError)
    async def extraction_error_handler(request: Request, exc: ExtractionError):
        return JSONResponse(
            status_code=400,
            content={
                "detail": str(exc),
                "code": "unsupported_document",
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.exception_handler(RetrievalError)
    async def retrieval_error_handler(request: Request, exc: RetrievalError):
        return JSONResponse(
            status_code=503,
            content={
                "detail": str(exc),
                "code": "retrieval_unavailable",
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    state_lock = threading.Lock()

    def rag_state() -> RAGState:
        """Build the retrieval stack on first use, not before the first byte.

        Chroma, the embedding model and the demo index take seconds to start
        on a cold serverless instance. Creating them in a startup hook blocked
        even the static shell, so the browser showed nothing until the whole
        stack was ready. Here the HTML and assets are served immediately and
        the first API call pays the initialisation cost once.
        """
        state = getattr(app.state, "rag", None)
        if state is not None:
            return state
        with state_lock:
            state = getattr(app.state, "rag", None)
            if state is None:
                state = RAGState(settings)
                app.state.rag = state
        return state

    def index_and_persist(document_id: str) -> None:
        """Index in the background, then refresh the on-disk snapshot."""
        rag_state().ingestion.index_document(document_id)
        rag_state().autosave_snapshot()

    def readable_document(document_id: str, request: Request) -> dict[str, Any]:
        state = rag_state()
        document = state.db.get_document(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found.")
        if _is_admin(request, settings):
            return document
        if document.get("is_demo"):
            return document
        if document.get("owner_token") == request.state.session_id:
            return document
        raise HTTPException(status_code=404, detail="Document not found.")

    def mutable_document(document_id: str, request: Request) -> dict[str, Any]:
        document = readable_document(document_id, request)
        if _is_admin(request, settings):
            return document
        if document.get("is_demo"):
            raise HTTPException(
                status_code=403, detail="Demo documents cannot be modified."
            )
        return document

    # ------------------------------------------------------------------ meta
    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health() -> dict[str, Any]:
        return rag_state().health()

    @app.get("/api/config", tags=["system"])
    def config() -> dict[str, Any]:
        state = rag_state()
        public = settings.public_config()
        public.update(
            {
                "embedding_model": state.embedder.model_name,
                "llm_ready": state.health()["llm_configured"],
                "answer_mode": "extractive"
                if settings.llm_provider == "extractive"
                else settings.llm_provider,
                "reranker_model": state.reranker.model_name,
                "reranker_runtime": state.reranker.runtime,
                "rrf_k": settings.rrf_k,
                "retrieval_candidates": settings.retrieval_candidates,
                "upload_modes": ["pdf", "txt", "md"],
                "notes": state.startup_notes,
            }
        )
        return public

    @app.get("/api/stats", response_model=StatsResponse, tags=["system"])
    def stats(request: Request) -> dict[str, Any]:
        state = rag_state()
        # Match the document list: demo corpus + this session's uploads.
        counts = state.db.counts(
            owner_token=None
            if _is_admin(request, settings)
            else request.state.session_id
        )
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
            "limits": {
                "max_upload_mb": settings.max_upload_mb,
                "max_chunk_size": 4000,
                "min_chunk_size": 200,
                "max_documents": "uploads are private to the browser session",
                "rate_limit_per_minute": settings.rate_limit_per_minute,
                "rate_limit_backend": rate_limiter.backend,
                "upload_ttl_hours": settings.upload_ttl_hours,
                "snapshot_configured": bool(settings.snapshot_path),
                "persistence": (
                    "SQLite + Chroma under DATA_DIR. Vercel /tmp is ephemeral; "
                    "export POST /api/admin/snapshot and restore it after a redeploy, "
                    "or set SNAPSHOT_PATH to a mounted volume."
                ),
            },
        }

    @app.get("/api/demo", response_model=DemoInfoResponse, tags=["demo"])
    def demo_info(request: Request) -> dict[str, Any]:
        state = rag_state()
        # Keep the count consistent with /api/documents and /api/stats.
        counts = state.db.counts(
            owner_token=None
            if _is_admin(request, settings)
            else request.state.session_id
        )
        return {
            "documents": counts["documents"],
            "chunks": counts["chunks"],
            "example_questions": EXAMPLE_QUESTIONS,
            "mode_descriptions": mode_descriptions(settings),
            "disclaimer": DISCLAIMER,
        }

    # --------------------------------------------------------------- documents
    @app.get("/api/documents", response_model=DocumentListResponse, tags=["documents"])
    def list_documents(request: Request) -> dict[str, Any]:
        state = rag_state()
        documents = state.db.list_documents()
        if not _is_admin(request, settings):
            documents = [
                doc
                for doc in documents
                if doc.get("is_demo")
                or doc.get("owner_token") == request.state.session_id
            ]
        return {
            "documents": [_document_out(doc) for doc in documents],
            "total": len(documents),
        }

    @app.post("/api/documents/upload", response_model=DocumentOut, tags=["documents"])
    def upload_document(
        request: Request,
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        title: str | None = Form(None),
        chunk_size: int | None = Form(None),
        chunk_overlap: int | None = Form(None),
        wait: bool = Form(False),
    ):
        state = rag_state()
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
                owner_token=request.state.session_id,
            )
        except IngestionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Upload ingestion failed")
            raise HTTPException(
                status_code=400, detail="The document could not be ingested."
            ) from exc
        out = _document_out(document, duplicate=duplicate)
        if not duplicate and not wait and document.get("status") == "queued":
            background_tasks.add_task(index_and_persist, document["id"])
            return JSONResponse(status_code=202, content=out.model_dump())
        if not duplicate:
            state.autosave_snapshot()
        return out

    @app.delete("/api/documents/{document_id}", tags=["documents"])
    def delete_document(document_id: str, request: Request) -> dict[str, Any]:
        state = rag_state()
        mutable_document(document_id, request)
        if not state.ingestion.delete(document_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        state.autosave_snapshot()
        return {"deleted": True, "document_id": document_id}

    @app.post("/api/documents/{document_id}/reindex", response_model=DocumentOut, tags=["documents"])
    def reindex_document(
        document_id: str,
        request: Request,
        background_tasks: BackgroundTasks,
        wait: bool = False,
    ):
        state = rag_state()
        document = readable_document(document_id, request)
        if wait:
            state.ingestion.reindex(document_id, sync=True)
            state.autosave_snapshot()
        else:
            state.ingestion.reindex(document_id, sync=False)
            background_tasks.add_task(index_and_persist, document_id)
        return _document_out(state.db.get_document(document_id) or document)

    @app.get(
        "/api/documents/{document_id}/chunks",
        response_model=ChunkListResponse,
        tags=["documents"],
    )
    def document_chunks(document_id: str, request: Request) -> dict[str, Any]:
        state = rag_state()
        document = readable_document(document_id, request)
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
    def search(payload: SearchRequest, request: Request) -> SearchResponse:
        state = rag_state()
        try:
            return state.retriever.search(
                payload.query,
                mode=payload.mode,
                top_k=payload.top_k,
                rerank=payload.rerank,
                owner_token=request.state.session_id,
            )
        except RetrievalError:
            raise
        except Exception as exc:
            logger.exception("Search failed")
            raise HTTPException(status_code=500, detail="Search failed.") from exc

    @app.post("/api/ask", response_model=AnswerResponse, tags=["retrieval"])
    def ask(payload: AskRequest, request: Request) -> AnswerResponse:
        state = rag_state()
        question = normalise_whitespace(payload.prompt)
        if not question:
            raise HTTPException(status_code=422, detail="A question is required.")
        try:
            return state.answerer.ask(
                question,
                mode=payload.mode,
                top_k=payload.top_k,
                rerank=payload.rerank,
                owner_token=request.state.session_id,
            )
        except RetrievalError:
            raise
        except Exception as exc:
            logger.exception("Answer generation failed")
            raise HTTPException(
                status_code=500, detail="Answer generation failed."
            ) from exc

    # ------------------------------------------------------------- evaluation
    @app.get("/api/evaluation", response_model=EvaluationResponse, tags=["evaluation"])
    def evaluation() -> dict[str, Any]:
        state = rag_state()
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
    def admin_rebuild(request: Request) -> dict[str, Any]:
        state = rag_state()
        if not _is_admin(request, settings):
            raise HTTPException(status_code=403, detail="Admin token missing or invalid.")
        state.ingestion.rebuild_all()
        state.autosave_snapshot()
        return {"rebuilt": True, "chunks": state.db.counts()["chunks"]}

    @app.post("/api/admin/gc", tags=["system"])
    def admin_gc(request: Request) -> dict[str, Any]:
        state = rag_state()
        if not _is_admin(request, settings):
            raise HTTPException(status_code=403, detail="Admin token missing or invalid.")
        result = state.ingestion.garbage_collect()
        state.autosave_snapshot()
        return {"collected": True, **result, "chunks": state.db.counts()["chunks"]}

    @app.get("/api/admin/snapshot", tags=["system"])
    def admin_export_snapshot(request: Request) -> dict[str, Any]:
        """Export the whole corpus as portable JSON.

        This is the durability path for ephemeral hosts: download the snapshot,
        then POST it back after a redeploy. Vectors are rebuilt from chunks.
        """
        state = rag_state()
        if not _is_admin(request, settings):
            raise HTTPException(status_code=403, detail="Admin token missing or invalid.")
        return state.export_snapshot()

    @app.post("/api/admin/snapshot", tags=["system"])
    def admin_import_snapshot(payload: dict[str, Any], request: Request) -> dict[str, Any]:
        """Replace the corpus with a previously exported snapshot."""
        state = rag_state()
        if not _is_admin(request, settings):
            raise HTTPException(status_code=403, detail="Admin token missing or invalid.")
        try:
            result = state.import_snapshot(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state.autosave_snapshot()
        return {"restored": True, **result, "chunks": state.db.counts()["chunks"]}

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
    # Vercel overwrites these with the client address, and x-vercel-forwarded-for
    # survives a proxy placed in front of Vercel, so it is the best value there.
    for header in ("x-vercel-forwarded-for", "x-real-ip"):
        candidate = _valid_ip(request.headers.get(header))
        if candidate:
            return candidate
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        # The last hop is the one appended by the trusted proxy. Taking the
        # first value lets a client spoof its own limiter bucket.
        parts = [part.strip() for part in forwarded.split(",") if part.strip()]
        if parts and _valid_ip(parts[-1]):
            return parts[-1]
    return request.client.host if request.client else "unknown"


def _valid_ip(value: str | None) -> str | None:
    """Return ``value`` when it is a single IP address, else ``None``.

    Unvalidated header values would otherwise become unbounded limiter keys.
    """
    candidate = (value or "").strip()
    if not candidate:
        return None
    try:
        ipaddress.ip_address(candidate)
    except ValueError:
        return None
    return candidate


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
