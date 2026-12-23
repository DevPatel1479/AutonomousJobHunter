from __future__ import annotations

import html
import logging
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import httpx
from pydantic import ValidationError

from app.models.enums import EmploymentType, WorkMode
from app.schemas.job import NormalizedJobRecord
from app.services.job_discovery.adapter import (
    DiscoveryPage,
    DiscoveryQuery,
    JobSourceAdapter,
    SourceParseError,
)
from app.services.job_discovery.http_client import SecureAsyncHTTPClient
from app.services.job_discovery.normalization import (
    normalize_company_name,
    normalize_employment_type,
    normalize_location,
    normalize_salary,
    normalize_skills,
    normalize_title,
    normalize_url,
    normalize_whitespace,
)

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MAX_DESCRIPTION_LEN = 100_000


def _clean_html_text(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    unescaped = html.unescape(raw)
    stripped = _HTML_TAG_RE.sub(" ", unescaped)
    normalized = normalize_whitespace(stripped)
    if not normalized:
        return None
    return normalized[:_MAX_DESCRIPTION_LEN]


def _parse_iso_datetime(value: object) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        return None


def _parse_job_type(raw: object) -> EmploymentType:
    if isinstance(raw, list):
        for item in raw:
            mapped = normalize_employment_type(str(item))
            if mapped is not EmploymentType.UNKNOWN:
                return mapped
        return EmploymentType.UNKNOWN
    if isinstance(raw, str):
        return normalize_employment_type(raw)
    return EmploymentType.UNKNOWN


def _parse_skills(raw_record: Mapping[str, Any]) -> list[str]:
    tags: list[str] = []
    industry = raw_record.get("jobIndustry")
    if isinstance(industry, list):
        tags.extend(str(item) for item in industry if item)
    elif isinstance(industry, str):
        tags.append(industry)
    return normalize_skills(tags)


class JobicySourceAdapter(JobSourceAdapter):
    """Adapter for the official Jobicy Unified Public Jobs API (`https://jobicy.com/api/jobs`).

    Official documentation: https://jobi.cy/apidocs
    - Free, no API key required for public GET requests.
    - Rate limit: 30 req/s per IP (respect Retry-After on HTTP 429).
    - Data window: remote listings published within the last 7 days.
    - Attribution: retains official `url` pointing back to Jobicy.
    """

    source_name = "jobicy"
    BASE_URL = "https://jobicy.com/api/jobs"
    ALLOWED_HOSTS = frozenset({"jobicy.com"})
    default_timeout_seconds = 15.0

    def __init__(
        self,
        *,
        http_client: SecureAsyncHTTPClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = http_client or SecureAsyncHTTPClient(
            source_name=self.source_name,
            allowed_hosts=self.ALLOWED_HOSTS,
            read_timeout=self.default_timeout_seconds,
            transport=transport,
        )

    def _build_params(self, query: DiscoveryQuery) -> dict[str, str | int]:
        params: dict[str, str | int] = {"count": min(100, query.page_size)}
        if query.cursor:
            params["cursor"] = query.cursor
        if query.keywords:
            params["tag"] = query.keywords.strip().lower()
        if query.location:
            params["geo"] = query.location.strip().lower()
        return params

    async def fetch_page(self, query: DiscoveryQuery) -> DiscoveryPage:
        """Fetch one cursor-paginated page from Jobicy's unified public endpoint."""
        response = await self._client.get_json(
            self.BASE_URL,
            params=self._build_params(query),
            timeout_seconds=min(query.timeout_seconds, self.default_timeout_seconds),
        )

        payload = response.data
        if not isinstance(payload, dict):
            raise SourceParseError(
                self.source_name,
                "Expected a JSON object from Jobicy API.",
            )

        raw_jobs = payload.get("jobs")
        if raw_jobs is None:
            raw_jobs = []
        if not isinstance(raw_jobs, list):
            raise SourceParseError(
                self.source_name,
                "Expected 'jobs' field to be a list.",
            )

        records: list[NormalizedJobRecord] = []
        failed_count = 0
        errors: list[str] = []

        for raw_item in raw_jobs:
            if not isinstance(raw_item, Mapping):
                failed_count += 1
                if len(errors) < 10:
                    errors.append("record_not_object")
                continue
            try:
                records.append(self.normalize_record(raw_item))
            except (SourceParseError, ValidationError, ValueError) as exc:
                failed_count += 1
                if len(errors) < 10:
                    errors.append(f"record_parse_error:{type(exc).__name__}")

        next_cursor = payload.get("nextCursor")
        if not isinstance(next_cursor, str) or not next_cursor.strip():
            next_cursor = None
        has_more = bool(payload.get("hasMore")) and next_cursor is not None

        return DiscoveryPage(
            source_name=self.source_name,
            records=records,
            next_cursor=next_cursor,
            next_page=None,
            has_more=has_more,
            raw_count=len(raw_jobs),
            failed_count=failed_count,
            errors=errors,
        )

    def normalize_record(self, raw_record: Mapping[str, Any]) -> NormalizedJobRecord:
        """Map one Jobicy JSON job item into a validated NormalizedJobRecord."""
        raw_id = raw_record.get("id")
        external_job_id = str(raw_id).strip() if raw_id is not None else None

        raw_title = raw_record.get("jobTitle")
        if not raw_title or not isinstance(raw_title, str):
            raise SourceParseError(self.source_name, "Job item missing jobTitle.")
        title = normalize_title(html.unescape(raw_title))

        raw_company = raw_record.get("companyName")
        if not raw_company or not isinstance(raw_company, str):
            raise SourceParseError(self.source_name, "Job item missing companyName.")
        company_name = normalize_company_name(html.unescape(raw_company))
        if not company_name:
            raise SourceParseError(self.source_name, "Job item has empty companyName.")

        raw_url = raw_record.get("url")
        original_url = raw_url.strip() if isinstance(raw_url, str) and raw_url.strip() else None
        canonical_url: str | None = None
        if original_url is not None:
            try:
                canonical_url = normalize_url(original_url)
            except ValueError:
                canonical_url = None

        raw_salary_min = raw_record.get("salaryMin")
        raw_salary_max = raw_record.get("salaryMax")
        raw_currency = raw_record.get("salaryCurrency")
        try:
            salary = normalize_salary(raw_salary_min, raw_salary_max, raw_currency)
        except ValueError:
            salary = normalize_salary(None, None, None)

        location = normalize_location(
            str(raw_record["jobGeo"]) if raw_record.get("jobGeo") else None
        )
        description = _clean_html_text(
            raw_record.get("jobDescription") or raw_record.get("jobExcerpt")
        )
        pub_date = _parse_iso_datetime(raw_record.get("pubDate"))
        expiry_date = _parse_iso_datetime(raw_record.get("expiryDate"))
        if pub_date is not None and expiry_date is not None and expiry_date < pub_date:
            expiry_date = None

        return NormalizedJobRecord(
            title=title,
            company_name=company_name,
            location=location,
            work_mode=WorkMode.REMOTE,  # Jobicy listings are remote jobs.
            employment_type=_parse_job_type(raw_record.get("jobType")),
            description=description,
            required_skills=_parse_skills(raw_record),
            experience_min=None,
            experience_max=None,
            salary_min=salary.salary_min,
            salary_max=salary.salary_max,
            salary_currency=salary.currency,
            original_url=original_url,
            canonical_url=canonical_url,
            source_name=self.source_name,
            external_job_id=external_job_id,
            published_at=pub_date,
            expires_at=expiry_date,
        )
