from __future__ import annotations

from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx

from app.services.job_discovery.adapter import JobSourceError, SourceParseError
from app.services.job_discovery.http_client import SecureAsyncHTTPClient
from app.services.job_discovery.normalization import normalize_url
from app.services.job_discovery.search_provider import (
    DiscoveredSearchResult,
    SearchProvider,
)


class SearXNGSearchProvider(SearchProvider):
    """Optional self-hosted SearXNG JSON search provider (no paid API key required).

    Never scrapes commercial search-engine HTML against terms of service.
    Requires an operator-configured HTTPS `DISCOVERY_SEARXNG_BASE_URL`.
    """

    provider_name = "searxng"

    def __init__(
        self,
        base_url: str,
        *,
        language: str = "en",
        categories: str = "general",
        default_timeout_seconds: float = 12.0,
        http_client: SecureAsyncHTTPClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() != "https" or not parsed.hostname:
            raise ValueError("SearXNG base URL must be a valid https:// URL.")
        self.base_url = cleaned
        self.language = (language or "en").strip()
        self.categories = (categories or "general").strip()
        self.default_timeout_seconds = default_timeout_seconds
        self._http = http_client or SecureAsyncHTTPClient(
            source_name=self.provider_name,
            allowed_hosts=frozenset({parsed.hostname.lower()}),
            transport=transport,
        )

    async def search(
        self,
        query: str,
        *,
        max_results: int = 10,
        page: int = 1,
        timeout_seconds: float | None = None,
    ) -> list[DiscoveredSearchResult]:
        if not query or not query.strip():
            return []
        bounded_page = max(1, min(page, 10))
        bounded_max = max(1, min(max_results, 50))
        timeout = timeout_seconds if timeout_seconds is not None else self.default_timeout_seconds

        resp = await self._http.get_json(
            f"{self.base_url}/search",
            params={
                "q": query.strip(),
                "format": "json",
                "categories": self.categories,
                "language": self.language,
                "pageno": bounded_page,
            },
            timeout_seconds=timeout,
        )
        if not isinstance(resp.data, dict) or not isinstance(resp.data.get("results"), list):
            raise SourceParseError(self.provider_name, "SearXNG response missing 'results' list.")

        seen_urls: set[str] = set()
        results: list[DiscoveredSearchResult] = []
        retrieved_at = datetime.now(timezone.utc)
        for item in resp.data["results"]:
            if not isinstance(item, dict):
                continue
            raw_url = item.get("url")
            if not isinstance(raw_url, str) or not raw_url.startswith("https://"):
                continue
            try:
                canon = normalize_url(raw_url) or raw_url
            except ValueError:
                continue
            if canon in seen_urls:
                continue
            seen_urls.add(canon)
            engine = item.get("engine")
            engines = item.get("engines")
            engine_label = (
                str(engine).strip()
                if isinstance(engine, str) and engine.strip()
                else (", ".join(str(e) for e in engines[:3]) if isinstance(engines, list) and engines else None)
            )
            results.append(
                DiscoveredSearchResult(
                    url=raw_url,
                    title=str(item.get("title") or "").strip() or None,
                    snippet=str(item.get("content") or "").strip() or None,
                    provider_name=self.provider_name,
                    query_used=query.strip(),
                    engine=engine_label,
                    retrieved_at=retrieved_at,
                )
            )
            if len(results) >= bounded_max:
                break
        return results

    async def check_health(self, *, timeout_seconds: float = 5.0) -> tuple[str, str]:
        """Perform a lightweight connectivity check without fabricating results."""
        try:
            await self.search("health check", max_results=1, page=1, timeout_seconds=timeout_seconds)
            return ("available", "SearXNG JSON endpoint responded successfully.")
        except JobSourceError as exc:
            return ("unavailable", f"SearXNG check failed: {exc.message[:160]}")
        except Exception as exc:
            return ("unavailable", f"SearXNG check error: {type(exc).__name__}")
