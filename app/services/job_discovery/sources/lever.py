from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

import httpx

from app.models.enums import EmploymentType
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
    normalize_description,
    normalize_employment_type,
    normalize_location,
    normalize_title,
    normalize_url,
    normalize_whitespace,
    normalize_work_mode,
)

_LEVER_API_HOST = "api.lever.co"
_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _ms_to_dt(raw: Any) -> datetime | None:
    if isinstance(raw, (int, float)) and raw > 0:
        return datetime.fromtimestamp(raw / 1000.0, tz=timezone.utc)
    return None


class LeverPostingsAdapter(JobSourceAdapter):
    """Official public Lever Postings API adapter (read-only, no API key)."""

    source_name = "lever"

    def __init__(
        self,
        company_slug: str,
        *,
        http_client: SecureAsyncHTTPClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        slug = company_slug.strip().lower()
        if not _SAFE_SLUG_RE.match(slug):
            raise ValueError(f"Invalid Lever company slug: {company_slug!r}")
        self.company_slug = slug
        self._http = http_client or SecureAsyncHTTPClient(
            source_name=self.source_name,
            allowed_hosts=frozenset({_LEVER_API_HOST}),
            transport=transport,
        )

    def normalize_record(self, raw_record: Mapping[str, Any]) -> NormalizedJobRecord:
        job_id = raw_record.get("id")
        title = normalize_title(str(raw_record.get("text") or ""))
        if not job_id or not title:
            raise ValueError("Lever record missing id or text.")

        categories = raw_record.get("categories")
        cat_map = categories if isinstance(categories, Mapping) else {}
        loc_name = cat_map.get("location")
        commitment = cat_map.get("commitment")
        workplace = str(raw_record.get("workplaceType") or "")
        desc_raw = raw_record.get("descriptionPlain") or raw_record.get("description") or ""
        description = normalize_description(str(desc_raw))
        raw_url = raw_record.get("hostedUrl")

        work_mode = normalize_work_mode(f"{workplace} {loc_name or ''} {title}")
        emp_type = normalize_employment_type(str(commitment or ""))
        if emp_type is EmploymentType.UNKNOWN and "intern" in title.lower():
            emp_type = EmploymentType.INTERNSHIP
        return NormalizedJobRecord(
            title=title,
            company_name=normalize_company_name(self.company_slug.replace("-", " ").title()),
            location=normalize_location(str(loc_name) if loc_name else None),
            work_mode=work_mode,
            employment_type=emp_type,
            description=description,
            original_url=str(raw_url) if raw_url else None,
            canonical_url=normalize_url(str(raw_url)) if raw_url else None,
            source_name=self.source_name,
            external_job_id=f"{self.company_slug}:{job_id}",
            published_at=_ms_to_dt(raw_record.get("createdAt")),
        )

    async def fetch_page(self, query: DiscoveryQuery) -> DiscoveryPage:
        url = f"https://{_LEVER_API_HOST}/v0/postings/{self.company_slug}"
        page_limit = max(1, min(query.page_size, 50))
        skip = (max(1, query.page) - 1) * page_limit
        params: dict[str, str | int] = {
            "mode": "json",
            "limit": page_limit,
            "skip": skip,
        }
        resp = await self._http.get_json(
            url,
            params=params,
            timeout_seconds=min(query.timeout_seconds, self.default_timeout_seconds),
        )
        if not isinstance(resp.data, list):
            raise SourceParseError(self.source_name, "Lever response must be a JSON list.")

        kw_tokens = (
            [t for t in (normalize_whitespace(query.keywords) or "").lower().split() if len(t) >= 2]
            if query.keywords
            else []
        )
        records: list[NormalizedJobRecord] = []
        failed = 0
        errors: list[str] = []

        for item in resp.data:
            if not isinstance(item, Mapping):
                failed += 1
                continue
            try:
                rec = self.normalize_record(item)
            except Exception as exc:
                failed += 1
                if len(errors) < 5:
                    errors.append(type(exc).__name__)
                continue
            if kw_tokens:
                haystack = f"{rec.title} {rec.description or ''}".lower()
                if not any(tok in haystack for tok in kw_tokens):
                    continue
            records.append(rec)

        has_more = len(resp.data) >= page_limit and query.page < 5
        return DiscoveryPage(
            source_name=self.source_name,
            records=records,
            next_page=(query.page + 1) if has_more else None,
            has_more=has_more,
            raw_count=len(resp.data),
            failed_count=failed,
            errors=errors,
        )
