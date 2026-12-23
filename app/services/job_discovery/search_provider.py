from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.schemas.job import NormalizedJobRecord


@dataclass(frozen=True)
class DiscoveredSearchResult:
    """One URL discovered by a search provider before full page extraction."""

    url: str
    title: str | None = None
    snippet: str | None = None
    provider_name: str = ""
    query_used: str = ""
    engine: str | None = None
    retrieved_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class SearchProvider(ABC):
    """Replaceable abstraction for permitted internet search providers."""

    provider_name: str

    @abstractmethod
    async def search(
        self,
        query: str,
        *,
        max_results: int = 10,
        page: int = 1,
        timeout_seconds: float = 15.0,
    ) -> list[DiscoveredSearchResult]:
        """Execute a search query and return deduplicated candidate URLs."""


class JobDiscoverySource(ABC):
    """Unified source entry executed by DiscoveryOrchestrator."""

    source_name: str

    @abstractmethod
    async def discover_jobs(
        self,
        keywords: str,
        *,
        location: str | None = None,
        limit: int = 20,
    ) -> list[NormalizedJobRecord]:
        """Discover normalized jobs matching keywords from a permitted source."""
