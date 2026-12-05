from __future__ import annotations

import logging
import threading
from functools import lru_cache

from .config import Settings, get_settings

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name, device=device, max_length=512)
        self._lock = threading.Lock()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        with self._lock:
            scores = self.model.predict(
                [(query, passage) for passage in passages],
                batch_size=16,
                show_progress_bar=False,
            )
        return [float(score) for score in scores]


@lru_cache
def get_reranker(settings: Settings | None = None) -> CrossEncoderReranker | None:
    settings = settings or get_settings()
    if not settings.enable_reranker:
        return None
    try:
        return CrossEncoderReranker(settings.reranker_model, settings.embedding_device)
    except Exception as exc:
        logger.exception("Reranker could not be loaded: %s", exc)
        return None
