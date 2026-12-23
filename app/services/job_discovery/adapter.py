from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field

from app.models.enums import WorkMode
from app.schemas.job import NormalizedJobRecord


class JobSourceError(Exception):
    """Base error raised by job source adapters."""

    def __init__(self, source_name: str, message: str) -> None:
        super().__init__(message)
        self.source_name = source_name
        self.message = message


class SourceTimeoutError(JobSourceError):
    """Raised when an external job source exceeds the configured request timeout."""


class SourceRateLimitedError(JobSourceError):
    """Raised when a permitted job source responds with rate limiting."""


class SourceUnavailableError(JobSourceError):
    """Raised when a permitted job source is temporarily unreachable."""


class SourceAuthenticationError(JobSourceError):
    """Raised when source credentials/tokens are rejected."""


class SourceParseError(JobSourceError):
    """Raised when a source payload cannot be parsed into NormalizedJobRecord."""


class DiscoveryQuery(BaseModel):
    """Validated query and pagination contract passed to JobSourceAdapter.fetch_page."""

    keywords: str | None = Field(default=None, max_length=255)
    location: str | None = Field(default=None, max_length=255)
    work_mode: WorkMode | None = None
    page: int = Field(default=1, ge=1, le=1000)
    page_size: int = Field(default=50, ge=1, le=100)
    cursor: str | None = Field(default=None, max_length=512)
    timeout_seconds: float = Field(default=15.0, gt=0.0, le=60.0)


class DiscoveryPage(BaseModel):
    """Structured result returned by a single paginated adapter fetch."""

    source_name: str = Field(..., min_length=1, max_length=100)
    records: list[NormalizedJobRecord] = Field(default_factory=list)
    next_cursor: str | None = None
    next_page: int | None = Field(default=None, ge=1)
    has_more: bool = False
    raw_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    errors: list[str] = Field(default_factory=list)


class JobSourceAdapter(ABC):
    """Abstract contract for permitted external job sources.

    Concrete adapters must:
    - Declare a stable, lowercase `source_name`.
    - Enforce `query.timeout_seconds` (bounded by `default_timeout_seconds`).
    - Return validated `NormalizedJobRecord` items inside `DiscoveryPage`.
    - Raise `JobSourceError` subclasses for transport/auth/rate/parse failures.
    - Never log full raw job descriptions or credentials.
    - Never fetch arbitrary user-supplied URLs (SSRF prevention).
    """

    source_name: str
    default_timeout_seconds: float = 15.0

    @abstractmethod
    async def fetch_page(self, query: DiscoveryQuery) -> DiscoveryPage:
        """Fetch and normalize a single page of jobs for the given query."""

    @abstractmethod
    def normalize_record(self, raw_record: Mapping[str, Any]) -> NormalizedJobRecord:
        """Normalize one raw source-specific payload into a NormalizedJobRecord."""
