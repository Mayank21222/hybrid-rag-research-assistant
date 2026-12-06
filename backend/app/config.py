from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProvider = Literal["sentence_transformers", "fastembed", "gemini", "hashing"]
LLMProvider = Literal["gemini", "openai", "ollama", "extractive"]
SearchMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "Hybrid RAG Research Assistant"
    app_version: str = "1.0.0"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    data_dir: Path = Path("./data")
    database_path: Path | None = None
    chroma_dir: Path | None = None
    upload_dir: Path | None = None

    demo_seed: bool = True
    demo_docs_dir: Path = Path(__file__).resolve().parent.parent / "data" / "demo_docs"
    evaluation_results_dir: Path = (
        Path(__file__).resolve().parent.parent / "evaluation" / "results"
    )
    evaluation_dataset_path: Path = (
        Path(__file__).resolve().parent.parent / "evaluation" / "golden_questions.json"
    )

    chunk_size: int = Field(default=900, ge=200, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    max_upload_mb: int = 15
    max_chunks_per_document: int = 2500

    # Embeddings
    embedding_provider: EmbeddingProvider = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"
    fastembed_cache_dir: Path | None = None
    gemini_api_key: str | None = None
    gemini_embedding_model: str = "gemini-embedding-001"
    hashing_dimensions: int = 384

    # Generation
    llm_provider: LLMProvider = "extractive"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_timeout_seconds: float = 35.0
    llm_max_output_tokens: int = 700
    llm_temperature: float = 0.1

    # Retrieval
    default_top_k: int = Field(default=5, ge=1, le=20)
    max_top_k: int = Field(default=20, ge=1, le=50)
    retrieval_candidates: int = Field(default=20, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    answerability_min_dense: float = 0.28
    enable_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # ONNX port of the same MiniLM cross-encoder, used by the FastEmbed profile
    # so the serverless deployment can rerank without PyTorch.
    fastembed_reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(default=20, ge=2, le=50)

    # API / security
    allowed_origins: str = "*"
    admin_token: str | None = None
    rate_limit_per_minute: int = 40
    upload_rate_limit_per_minute: int = 10

    # Shared rate limiting. When REDIS_URL is set (and the redis package is
    # installed) the counters live outside the function instance, so limits
    # survive scale-out and instance recycling. Without it the limiter falls
    # back to a pruned in-process window.
    redis_url: str | None = None
    rate_limit_backend: Literal["auto", "memory", "redis", "upstash"] = "auto"
    redis_timeout_seconds: float = 0.25

    # Upstash serverless Redis (REST). Preferred on Vercel: no TCP connection
    # and no extra dependency, since calls go through urllib. When both are set
    # the limiter and the corpus snapshot use Upstash even if REDIS_URL is unset.
    upstash_redis_rest_url: str | None = None
    upstash_redis_rest_token: str | None = None

    # Optional OCR for image-only PDFs. When set, a scanned PDF is sent to the
    # OCR.space API and its text is extracted instead of being rejected.
    ocr_space_api_key: str | None = None

    # Persistence / maintenance
    # Optional JSON snapshot. When set, an empty database restores from it at
    # startup and the admin export writes it back. Point this at a mounted
    # volume (or copy it off-box) for durability across deployments.
    snapshot_path: Path | None = None
    # Uploads older than this are removed by the startup/admin garbage
    # collector. 0 disables age-based cleanup.
    upload_ttl_hours: int = Field(default=168, ge=0, le=24 * 365)
    gc_orphan_vectors: bool = True

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_must_be_smaller_than_chunk(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 900)
        if value >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return value

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalise_llm_provider(cls, value: str) -> str:
        value = (value or "extractive").strip().lower()
        aliases = {
            "none": "extractive",
            "fallback": "extractive",
            "google": "gemini",
            "groq": "openai",
            "openrouter": "openai",
            "openai-compatible": "openai",
        }
        return aliases.get(value, value)

    @property
    def llm_configured(self) -> bool:
        """Whether the selected provider has the credentials it needs."""
        if self.llm_provider == "gemini":
            return bool(self.gemini_api_key or self.llm_api_key)
        if self.llm_provider == "openai":
            return bool(self.llm_api_key or self.llm_base_url)
        if self.llm_provider == "ollama":
            # The client defaults to http://localhost:11434 when no base URL is set.
            return True
        return False

    @property
    def allowed_origin_list(self) -> list[str]:
        if self.allowed_origins.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def resolved_database_path(self) -> Path:
        return self.database_path or (self.data_dir / "app.db")

    @property
    def resolved_chroma_dir(self) -> Path:
        return self.chroma_dir or (self.data_dir / "chroma")

    @property
    def resolved_upload_dir(self) -> Path:
        return self.upload_dir or (self.data_dir / "uploads")

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.resolved_database_path.parent,
            self.resolved_chroma_dir,
            self.resolved_upload_dir,
        ):
            Path(path).mkdir(parents=True, exist_ok=True)
        if self.snapshot_path:
            Path(self.snapshot_path).parent.mkdir(parents=True, exist_ok=True)

    def public_config(self) -> dict:
        return {
            "app_name": self.app_name,
            "version": self.app_version,
            "environment": self.app_env,
            "embedding_provider": self.embedding_provider,
            "embedding_model": (
                self.gemini_embedding_model
                if self.embedding_provider == "gemini"
                else self.embedding_model
            ),
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model if self.llm_provider != "extractive" else None,
            "default_top_k": self.default_top_k,
            "max_top_k": self.max_top_k,
            "default_chunk_size": self.chunk_size,
            "default_chunk_overlap": self.chunk_overlap,
            "enable_reranker": self.enable_reranker,
            "modes": ["bm25", "dense", "hybrid", "hybrid_rerank"],
            "max_upload_mb": self.max_upload_mb,
            "persistence": {
                "snapshot_configured": bool(self.snapshot_path),
                "upload_ttl_hours": self.upload_ttl_hours,
                "rate_limit_backend": self.rate_limit_backend,
                "redis_configured": bool(self.redis_url),
            },
        }


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    # Railway / some hosts inject PORT but never mutate DATA_DIR implicitly.
    if os.getenv("DATA_DIR"):
        settings.data_dir = Path(os.environ["DATA_DIR"])
    settings.ensure_directories()
    return settings
