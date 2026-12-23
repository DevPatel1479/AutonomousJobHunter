from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request, status

from app.core.config import Settings, get_settings


class InMemoryRateLimiter:
    """Thread-safe sliding-window in-memory rate limiter for single-worker MVP use.

    IMPORTANT: State lives strictly inside one Python process. It does NOT provide
    distributed protection across multiple workers or replicas; configure
    reverse-proxy/gateway rate limiting in staging and production.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int, window_seconds: int) -> tuple[bool, int]:
        """Record an attempt and return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                retry_after = max(1, int(bucket[0] + window_seconds - now) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all in-memory buckets (used in tests)."""
        with self._lock:
            self._buckets.clear()


rate_limiter = InMemoryRateLimiter()


def _client_key(request: Request, scope: str) -> str:
    host = request.client.host if request.client else "unknown"
    return f"{scope}:{host}"


def make_rate_limit_dependency(
    scope: str,
    limit_attr: str,
    window_attr: str,
):
    """Build a FastAPI dependency enforcing a configurable per-IP rate limit."""

    def _enforce(
        request: Request,
        settings: Settings = Depends(get_settings),
    ) -> None:
        if not settings.rate_limit_enabled:
            return
        limit = getattr(settings, limit_attr)
        window = getattr(settings, window_attr)
        allowed, retry_after = rate_limiter.check(
            _client_key(request, scope),
            limit=limit,
            window_seconds=window,
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

    return _enforce


register_rate_limit = make_rate_limit_dependency(
    "auth_register",
    "rate_limit_register_per_window",
    "rate_limit_window_seconds",
)
login_rate_limit = make_rate_limit_dependency(
    "auth_login",
    "rate_limit_login_per_window",
    "rate_limit_window_seconds",
)
resume_processing_rate_limit = make_rate_limit_dependency(
    "resume_processing",
    "rate_limit_resume_per_window",
    "rate_limit_window_seconds",
)
