from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import httpx

from .config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    latency_ms: float


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = settings.llm_provider
        self.model = settings.llm_model
        self.client = httpx.Client(timeout=settings.llm_timeout_seconds)

    @property
    def configured(self) -> bool:
        if self.provider == "extractive":
            return False
        if self.provider == "gemini":
            return bool(self.settings.gemini_api_key)
        if self.provider == "openai":
            return bool(self.settings.llm_api_key)
        if self.provider == "ollama":
            return bool(self.settings.llm_base_url)
        return False

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model}" if self.configured else "extractive"

    def generate(self, system: str, user: str) -> LLMResult:
        started = time.perf_counter()
        if self.provider == "gemini":
            text = self._gemini(system, user)
        elif self.provider == "openai":
            text = self._openai(system, user)
        elif self.provider == "ollama":
            text = self._ollama(system, user)
        else:
            raise LLMError("No generative model is configured")
        return LLMResult(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def _gemini(self, system: str, user: str) -> str:
        if not self.settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": self.settings.llm_temperature,
                "maxOutputTokens": self.settings.llm_max_output_tokens,
                "responseMimeType": "application/json",
            },
        }
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self.client.post(
                    url,
                    params={"key": self.settings.gemini_api_key},
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise LLMError(f"Gemini transient error {response.status_code}")
                response.raise_for_status()
                data = response.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    raise LLMError(f"Gemini returned no candidates: {data}")
                parts = candidates[0].get("content", {}).get("parts") or []
                text = "".join(part.get("text", "") for part in parts).strip()
                if not text:
                    raise LLMError("Gemini returned an empty answer")
                return text
            except Exception as exc:
                last_error = exc
                time.sleep(1.0 * (attempt + 1))
        raise LLMError(str(last_error))

    def _openai(self, system: str, user: str) -> str:
        if not self.settings.llm_api_key:
            raise LLMError("LLM_API_KEY is not set")
        base_url = (self.settings.llm_base_url or "https://api.openai.com/v1").rstrip("/")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_output_tokens,
        }
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key}"}
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self.client.post(
                    f"{base_url}/chat/completions", json=payload, headers=headers
                )
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise LLMError(f"Provider transient error {response.status_code}")
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"].strip()
            except Exception as exc:
                last_error = exc
                time.sleep(1.0 * (attempt + 1))
        raise LLMError(str(last_error))

    def _ollama(self, system: str, user: str) -> str:
        base_url = (self.settings.llm_base_url or "http://localhost:11434").rstrip("/")
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "temperature": self.settings.llm_temperature,
                "num_predict": self.settings.llm_max_output_tokens,
            },
        }
        try:
            response = self.client.post(f"{base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
            return (data.get("message") or {}).get("content", "").strip()
        except Exception as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc


def extract_json_object(text: str) -> dict | None:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


@lru_cache
def get_llm_client(settings: Settings | None = None) -> LLMClient:
    return LLMClient(settings or get_settings())
