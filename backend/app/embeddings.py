from __future__ import annotations

import hashlib
import math
import re
import threading
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .config import Settings
from .text_utils import normalise_whitespace, tokenize


class EmbeddingError(RuntimeError):
    pass


class Embedder:
    """Lazy embedding backend.

    sentence_transformers is the real deployment path. The deterministic hashing
    backend exists so tests and offline development never need to download a
    model; it is always labelled as such in the API.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = settings.embedding_provider
        self._model = None
        self._fastembed = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        if self.provider == "gemini":
            return self.settings.gemini_embedding_model
        if self.provider == "hashing":
            return f"deterministic-hashing-{self.settings.hashing_dimensions}d"
        return self.settings.embedding_model

    @property
    def dimensions(self) -> int:
        if self.provider == "hashing":
            return self.settings.hashing_dimensions
        if self.provider == "gemini":
            return 768
        return 384

    def _load_fastembed(self):
        """ONNX Runtime backend: same small model, no PyTorch in memory."""
        if self._fastembed is not None:
            return self._fastembed
        with self._lock:
            if self._fastembed is not None:
                return self._fastembed
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:  # pragma: no cover
                raise EmbeddingError("fastembed is not installed.") from exc
            cache_dir = self.settings.fastembed_cache_dir or (
                self.settings.resolved_chroma_dir.parent / "fastembed"
            )
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            try:
                self._fastembed = TextEmbedding(
                    model_name=self.settings.embedding_model,
                    cache_dir=str(cache_dir),
                )
            except Exception as exc:  # pragma: no cover - network/model failure path
                raise EmbeddingError(
                    f"FastEmbed model '{self.settings.embedding_model}' could not be loaded: {exc}"
                ) from exc
            return self._fastembed

    def _load_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover
                raise EmbeddingError("sentence-transformers is not installed.") from exc
            try:
                self._model = SentenceTransformer(
                    self.settings.embedding_model,
                    device=self.settings.embedding_device,
                )
            except Exception as exc:  # pragma: no cover - network/model failure path
                raise EmbeddingError(
                    f"Embedding model '{self.settings.embedding_model}' could not be loaded: {exc}"
                ) from exc
            return self._model

    def warmup(self) -> None:
        if self.provider == "sentence_transformers":
            self._load_model()
        elif self.provider == "fastembed":
            self._load_fastembed()

    def encode_documents(self, texts: Iterable[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        if self.provider == "hashing":
            return np.vstack([self._hash(text) for text in items]).astype(np.float32)
        if self.provider == "gemini":
            return self._encode_gemini(items, is_query=False)
        if self.provider == "fastembed":
            model = self._load_fastembed()
            return np.asarray(
                list(model.embed(items, batch_size=32)), dtype=np.float32
            )
        model = self._load_model()
        embeddings = model.encode(
            items,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        if self.provider == "hashing":
            return self._hash(query).astype(np.float32)
        if self.provider == "gemini":
            return self._encode_gemini([query], is_query=True)[0]
        if self.provider == "fastembed":
            model = self._load_fastembed()
            return np.asarray(
                list(model.query_embed(query)), dtype=np.float32
            )[0]
        model = self._load_model()
        instruction = ""
        if "bge" in self.settings.embedding_model.lower():
            instruction = "Represent this sentence for searching relevant passages: "
        embedding = model.encode(
            instruction + query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embedding, dtype=np.float32)

    def _encode_gemini(self, texts: list[str], is_query: bool) -> np.ndarray:
        if not self.settings.gemini_api_key:
            raise EmbeddingError("GEMINI_API_KEY is required for Gemini embeddings.")
        import httpx

        model = self.settings.gemini_embedding_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
        payload = {
            "requests": [
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT",
                }
                for text in texts
            ]
        }
        try:
            response = httpx.post(
                url,
                params={"key": self.settings.gemini_api_key},
                json=payload,
                timeout=45,
            )
            response.raise_for_status()
            data = response.json()
            vectors = [item["values"] for item in data["embeddings"]]
            array = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(array, axis=1, keepdims=True)
            return array / np.maximum(norms, 1e-9)
        except Exception as exc:
            raise EmbeddingError(f"Gemini embedding request failed: {exc}") from exc

    def _hash(self, text: str) -> np.ndarray:
        dims = self.settings.hashing_dimensions
        vector = np.zeros(dims, dtype=np.float32)
        normalised = normalise_whitespace(text).casefold()
        tokens = tokenize(normalised)
        features: list[tuple[str, float]] = [(f"w:{token}", 1.0) for token in tokens]
        compact = re.sub(r"\s+", " ", normalised)
        for n in (3, 4):
            for index in range(max(0, len(compact) - n + 1)):
                features.append((f"c{n}:{compact[index:index + n]}", 0.35))
        features.extend(
            (f"id:{match.upper()}", 2.5)
            for match in re.findall(r"\b[a-z]{1,6}-\d{2,8}\b", normalised)
        )
        counts: dict[str, float] = {}
        for feature, weight in features:
            counts[feature] = counts.get(feature, 0.0) + weight
        for feature, value in counts.items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            number = int.from_bytes(digest, "big")
            index = number % dims
            sign = 1.0 if (number >> 63) & 1 else -1.0
            vector[index] += sign * (1.0 + math.log1p(value))
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector


class Reranker:
    """Cross-encoder reranker with two runtimes for the same model.

    The local and evaluation profiles use Sentence Transformers (PyTorch). The
    serverless profile cannot ship PyTorch, so there the same MiniLM cross
    encoder runs through FastEmbed's ONNX runtime. Keeping the real
    cross-encoder in both places means the fourth retrieval mode is the same
    operation everywhere, not a score blend in production.

    If neither runtime can load the model the caller keeps the deterministic
    blend and says so in the response notes.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._backend: str | None = None
        self._failed = False
        self._lock = threading.Lock()
        # Try the runtime that matches the embedding profile first: a serverless
        # install has no PyTorch, and a local install already has it loaded.
        self._preferred = (
            "fastembed"
            if settings.embedding_provider == "fastembed"
            else "sentence_transformers"
        )

    @property
    def backend(self) -> str | None:
        return self._backend

    @property
    def runtime(self) -> str:
        """The runtime this profile will try first, before any model load."""
        return "onnx" if self._preferred == "fastembed" else "torch"

    @property
    def model_name(self) -> str:
        if self._preferred == "fastembed":
            return self.settings.fastembed_reranker_model
        return self.settings.reranker_model

    @property
    def available(self) -> bool:
        return self.settings.enable_reranker and not self._failed

    def _load_fastembed(self):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError:  # pragma: no cover - profile without fastembed
            return None
        cache_dir = self.settings.fastembed_cache_dir or (
            self.settings.resolved_chroma_dir.parent / "fastembed"
        )
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        try:
            return TextCrossEncoder(
                model_name=self.settings.fastembed_reranker_model,
                cache_dir=str(cache_dir),
            )
        except Exception:  # pragma: no cover - download/model failure path
            return None

    def _load_torch(self):
        try:
            from sentence_transformers import CrossEncoder

            return CrossEncoder(
                self.settings.reranker_model,
                device=self.settings.embedding_device,
            )
        except Exception:  # pragma: no cover - profile without PyTorch
            return None

    def _load(self):
        if self._model is not None or self._failed:
            return self._model
        with self._lock:
            if self._model is not None or self._failed:
                return self._model
            order = (
                [("fastembed", self._load_fastembed), ("sentence_transformers", self._load_torch)]
                if self._preferred == "fastembed"
                else [("sentence_transformers", self._load_torch), ("fastembed", self._load_fastembed)]
            )
            for backend, loader in order:
                model = loader()
                if model is not None:
                    self._model = model
                    self._backend = backend
                    return model
            self._failed = True
            return None

    def score(self, query: str, texts: list[str]) -> list[float] | None:
        if not self.settings.enable_reranker or not texts:
            return None
        model = self._load()
        if model is None:
            return None
        try:
            if self._backend == "fastembed":
                scores = list(model.rerank(query, texts))
            else:
                scores = model.predict(
                    [(query, text) for text in texts], show_progress_bar=False
                )
            return [float(score) for score in np.asarray(scores).reshape(-1)]
        except Exception:
            self._failed = True
            return None
