from __future__ import annotations

import json
import logging
import threading
import time
import urllib.request
from collections import defaultdict, deque
from typing import Protocol

from .config import Settings

logger = logging.getLogger(__name__)


class RateLimiter(Protocol):
    backend: str

    def allow(self, client: str, now: float | None = None) -> bool: ...


class MemoryRateLimiter:
    """Fixed-window counter held in process memory.

    This is the fallback. It is cheap and correct for a single process, but a
    serverless host can run several instances, each with its own counters.
    """

    backend = "memory"

    def __init__(self, limit: int, window_seconds: int = 60):
        self.limit = max(1, limit)
        self.window_seconds = window_seconds
        self._windows: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            self._prune_all(now)
            window = self._windows[client]
            while window and now - window[0] > self.window_seconds:
                window.popleft()
            if len(window) >= self.limit:
                return False
            window.append(now)
            return True

    def _prune_all(self, now: float) -> None:
        # Keep the mapping bounded when many clients hit a public demo.
        if len(self._windows) <= 2048:
            return
        for key in list(self._windows):
            window = self._windows[key]
            while window and now - window[0] > self.window_seconds:
                window.popleft()
            if not window:
                del self._windows[key]


class RedisRateLimiter:
    """Shared fixed-window counter backed by Redis.

    Failures never turn into an outage: the limiter logs once per failure and
    falls back to the in-process window for that request.
    """

    backend = "redis"

    def __init__(
        self,
        url: str,
        limit: int,
        prefix: str,
        timeout_seconds: float = 0.25,
    ):
        self.limit = max(1, limit)
        self.prefix = prefix
        self._fallback = MemoryRateLimiter(limit)
        self._client = None
        try:
            import redis

            self._client = redis.Redis.from_url(
                url,
                socket_timeout=timeout_seconds,
                socket_connect_timeout=timeout_seconds,
                decode_responses=True,
            )
            self._client.ping()
        except Exception as exc:  # pragma: no cover - depends on deployment
            logger.warning(
                "Redis rate limiter unavailable (%s); using the in-memory fallback.",
                exc,
            )
            self._client = None

    def allow(self, client: str, now: float | None = None) -> bool:
        if self._client is None:
            return self._fallback.allow(client, now)
        now = time.time() if now is None else now
        window = int(now // 60)
        key = f"{self.prefix}:{client}:{window}"
        try:
            pipe = self._client.pipeline()
            pipe.incr(key)
            pipe.expire(key, 61)
            count, _ = pipe.execute()
            return int(count) <= self.limit
        except Exception as exc:  # pragma: no cover - depends on deployment
            logger.warning(
                "Redis rate limit check failed (%s); using the in-memory fallback.",
                exc,
            )
            return self._fallback.allow(client, now)


class UpstashRateLimiter:
    """Shared fixed-window counter backed by Upstash REST Redis.

    Uses the REST pipeline so it works on serverless hosts without a TCP
    connection or an extra dependency. Falls back to the in-process window on
    any transport or parse error.
    """

    backend = "upstash"

    def __init__(
        self,
        url: str,
        token: str,
        limit: int,
        prefix: str,
        timeout_seconds: float = 2.0,
    ):
        self.limit = max(1, limit)
        self.url = url.rstrip("/")
        self.token = token
        self.prefix = prefix
        self.timeout = timeout_seconds
        self._fallback = MemoryRateLimiter(limit)

    def allow(self, client: str, now: float | None = None) -> bool:
        if now is None:
            now = time.time()
        window = int(now // 60)
        key = f"{self.prefix}:{client}:{window}"
        try:
            body = json.dumps([["INCR", key], ["EXPIRE", key, 61]]).encode()
            request = urllib.request.Request(
                f"{self.url}/pipeline",
                data=body,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read())
            count = int((payload[0] or {}).get("result", 0))
            return count <= self.limit
        except Exception as exc:  # pragma: no cover - depends on deployment
            logger.warning(
                "Upstash rate limit check failed (%s); using the in-memory fallback.",
                exc,
            )
            return self._fallback.allow(client, now)


def build_rate_limiter(settings: Settings, limit: int, name: str) -> RateLimiter:
    backend = settings.rate_limit_backend
    if (
        (backend in {"auto", "upstash"})
        and settings.upstash_redis_rest_url
        and settings.upstash_redis_rest_token
    ):
        return UpstashRateLimiter(
            settings.upstash_redis_rest_url,
            settings.upstash_redis_rest_token,
            limit,
            prefix=f"hybrid-rag:{settings.app_env}:{name}",
            timeout_seconds=settings.redis_timeout_seconds,
        )
    if backend in {"auto", "redis"} and settings.redis_url:
        return RedisRateLimiter(
            settings.redis_url,
            limit,
            prefix=f"hybrid-rag:{settings.app_env}:{name}",
            timeout_seconds=settings.redis_timeout_seconds,
        )
    if backend == "redis" and not settings.redis_url:
        logger.warning(
            "RATE_LIMIT_BACKEND=redis but REDIS_URL is unset; using in-memory limits."
        )
    return MemoryRateLimiter(limit)
