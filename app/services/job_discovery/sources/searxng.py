from __future__ import annotations

from urllib.parse import urlparse

import httpx

from app.services.job_discovery.adapter import SourceParseError
from app.services.job_discovery.http_client import SecureAsyncHTTPClient
from app.services.job_discovery.normalization import normalize_url
from app.services.job_discovery.search_provider import (
    DiscoveredSearchResult,
    SearchProvider,
)


class SearXNGSearchProvider(SearchProvider):
    """Optional self-hosted SearXNG JSON search provider (no paid API key required).

    Never scrapes search-engine HTML against provider terms of service.
    Requires the operator to configure an HTTPS `DISCOVERY_SEARXNG_BASE_URL`.
    """

    provider_name = "searxng"

    def __init__(
        self,
        base_url: str,
        *,
        http_client: SecureAsyncHTTPClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() != "https" or not parsed.hostname:
            raise ValueError("SearXNG base URL must be a valid https:// URL.")
        self.base_url = cleaned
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
        timeout_seconds: float = 15.0,
    ) -> list[DiscoveredSearchResult]:
        if not query or not query.strip():
            return []
        resp = await self._http.get_json(
            f"{self.base_url}/search",
            params={"q": query.strip(), "format": "json", "categories": "general"},
            timeout_seconds=timeout_seconds,
        )
        if not isinstance(resp.data, dict) or not isinstance(resp.data.get("results"), list):
            raise SourceParseError(self.provider_name, "SearXNG response missing 'results' list.")

        seen_urls: set[str] = set()
        results: list[DiscoveredSearchResult] = []
        for item in resp.data["results"]:
            if not isinstance(item, dict):
                continue
            raw_url = item.get("url")
            if not isinstance(raw_url, str) or not raw_url.startswith("https://"):
                continue
            canon = normalize_url(raw_url) or raw_url
            if canon in seen_urls:
                continue
            seen_urls.add(canon)
            results.append(
                DiscoveredSearchResult(
                    url=raw_url,
                    title=str(item.get("title") or "").strip() or None,
                    snippet=str(item.get("content") or "").strip() or None,
                    provider_name=self.provider_name,
                    query_used=query.strip(),
                )
            )
            if len(results) >= max_results:
                break
        return results
