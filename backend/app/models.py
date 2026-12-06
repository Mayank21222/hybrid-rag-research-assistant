from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

SearchMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class DocumentOut(BaseModel):
    id: str
    title: str
    filename: str
    file_type: str
    sha256: str
    size_bytes: int
    page_count: int | None = None
    chunk_count: int = 0
    status: str
    error: str | None = None
    is_demo: bool = False
    created_at: str
    indexed_at: str | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    extraction_notes: str | None = None
    progress: int = 0
    duplicate: bool = False


class DocumentListResponse(BaseModel):
    documents: list[DocumentOut]
    total: int


class ChunkOut(BaseModel):
    id: str
    document_id: str
    document_title: str
    chunk_index: int
    page: int | None = None
    section: str | None = None
    text: str
    contextual_text: str
    token_count: int
    injection_suspected: bool = False


class ChunkListResponse(BaseModel):
    document: DocumentOut
    chunks: list[ChunkOut]
    total: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    rerank: bool | None = None


class AskRequest(BaseModel):
    """Ask accepts either ``query`` (the browser/API convention) or ``question``.

    ``query`` used to be required because ``AskRequest`` inherited from
    ``SearchRequest``, which made the documented ``question`` field unusable on
    its own. Both are optional here, and at least one non-empty value is
    required.
    """

    query: str | None = Field(default=None, max_length=2000)
    question: str | None = Field(default=None, max_length=2000)
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    rerank: bool | None = None

    @model_validator(mode="after")
    def _require_prompt(self) -> AskRequest:
        if not (self.question or self.query or "").strip():
            raise ValueError("A non-empty question or query is required.")
        return self

    @property
    def prompt(self) -> str:
        return (self.question or self.query or "").strip()


class RetrievalResult(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    filename: str
    page: int | None = None
    section: str | None = None
    text: str
    contextual_text: str
    score: float
    bm25_score: float | None = None
    dense_score: float | None = None
    rerank_score: float | None = None
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    exact_identifier_match: bool = False
    injection_suspected: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    results: list[RetrievalResult]
    timings_ms: dict[str, float]
    total_results: int
    notes: list[str] = Field(default_factory=list)


class CitationOut(BaseModel):
    index: int
    source_id: str
    chunk_id: str
    document_id: str
    document_title: str
    filename: str
    page: int | None = None
    section: str | None = None
    quote: str
    verified: bool
    verification_method: str
    match_score: float
    location: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    answer_kind: Literal["llm", "extractive", "abstention"]
    answerable: bool
    abstained: bool
    abstention_reason: str | None = None
    model: str
    citations: list[CitationOut]
    citation_verification_rate: float
    unverified_citations: list[dict[str, Any]] = Field(default_factory=list)
    retrieved: list[RetrievalResult]
    mode: SearchMode
    injection_warnings: list[dict[str, Any]] = Field(default_factory=list)
    context_used: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float]
    notes: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"]
    version: str
    environment: str
    uptime_seconds: float
    database: bool
    bm25_ready: bool
    vector_store: bool
    embedding_provider: str
    embedding_model: str
    llm_provider: str
    llm_model: str | None
    llm_configured: bool
    documents: int
    chunks: int
    vector_chunks: int
    checks: dict[str, Any]


class StatsResponse(BaseModel):
    documents: int
    indexed_documents: int
    failed_documents: int
    chunks: int
    demo_documents: int
    total_bytes: int
    modes: list[str]
    embedding_model: str
    embedding_provider: str
    llm_provider: str
    llm_model: str | None
    reranker_enabled: bool
    latest_evaluation: dict[str, Any] | None = None
    limits: dict[str, Any] = Field(default_factory=dict)


class EvaluationModeResult(BaseModel):
    mode: str
    label: str
    recall_at_5: float
    hit_rate_at_5: float
    mrr: float
    citation_verification_rate: float
    answer_accuracy: float
    abstention_rate_unanswerable: float
    false_abstention_rate: float
    mean_latency_ms: float
    p95_latency_ms: float
    queries: int


class EvaluationResponse(BaseModel):
    available: bool
    corpus_type: str
    dataset_name: str | None = None
    generated_at: str | None = None
    dataset_size: int = 0
    answerable_questions: int | None = None
    unanswerable_questions: int | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    answer_mode: str | None = None
    reranker_model: str | None = None
    best_mode: str | None = None
    modes: list[EvaluationModeResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class DemoInfoResponse(BaseModel):
    documents: int
    chunks: int
    example_questions: list[str]
    mode_descriptions: dict[str, str]
    disclaimer: str


class ErrorResponse(BaseModel):
    detail: str
    code: str = "error"
