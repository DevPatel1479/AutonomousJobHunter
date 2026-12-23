from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

import httpx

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
    normalize_description,
    normalize_employment_type,
    normalize_location,
    normalize_title,
    normalize_url,
    normalize_whitespace,
    normalize_work_mode,
)

logger = logging.getLogger(__name__)

_GREENHOUSE_API_HOST = "boards-api.greenhouse.io"
_SAFE_BOARD_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _parse_iso_dt(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class GreenhouseBoardAdapter(JobSourceAdapter):
    """Official public Greenhouse Job Board API adapter (read-only, no API key)."""

    source_name = "greenhouse"

    def __init__(
        self,
        board_token: str,
        *,
        http_client: SecureAsyncHTTPClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        token = board_token.strip().lower()
        if not _SAFE_BOARD_RE.match(token):
            raise ValueError(f"Invalid Greenhouse board token: {board_token!r}")
        self.board_token = token
        self._http = http_client or SecureAsyncHTTPClient(
            source_name=self.source_name,
            allowed_hosts=frozenset({_GREENHOUSE_API_HOST}),
            transport=transport,
        )

    def normalize_record(self, raw_record: Mapping[str, Any]) -> NormalizedJobRecord:
        job_id = raw_record.get("id")
        title = normalize_title(str(raw_record.get("title") or ""))
        if not job_id or not title:
            raise ValueError("Greenhouse record missing id or title.")

        raw_url = raw_record.get("absolute_url")
        loc_obj = raw_record.get("location")
        loc_name = loc_obj.get("name") if isinstance(loc_obj, Mapping) else None
        description = normalize_description(str(raw_record.get("content") or ""))
        work_mode = normalize_work_mode(f"{loc_name or ''} {title} {description or ''}")
        emp_type = normalize_employment_type(title)

        return NormalizedJobRecord(
            title=title,
            company_name=normalize_company_name(self.board_token.replace("-", " ").title()),
            location=normalize_location(loc_name),
            work_mode=work_mode if work_mode is not WorkMode.UNKNOWN else WorkMode.UNKNOWN,
            employment_type=emp_type if emp_type is not EmploymentType.UNKNOWN else EmploymentType.UNKNOWN,
            description=description,
            original_url=str(raw_url) if raw_url else None,
            canonical_url=normalize_url(str(raw_url)) if raw_url else None,
            source_name=self.source_name,
            external_job_id=f"{self.board_token}:{job_id}",
            published_at=_parse_iso_dt(raw_record.get("updated_at")),
        )

    async def fetch_page(self, query: DiscoveryQuery) -> DiscoveryPage:
        url = f"https://{_GREENHOUSE_API_HOST}/v1/boards/{self.board_token}/jobs"
        resp = await self._http.get_json(
            url,
            params={"content": "true"},
            timeout_seconds=min(query.timeout_seconds, self.default_timeout_seconds),
        )
        if not isinstance(resp.data, Mapping) or not isinstance(resp.data.get("jobs"), list):
            raise SourceParseError(self.source_name, "Greenhouse response missing 'jobs' list.")

        kw_tokens = (
            [t for t in (normalize_whitespace(query.keywords) or "").lower().split() if len(t) >= 2]
            if query.keywords
            else []
        )
        records: list[NormalizedJobRecord] = []
        failed = 0
        errors: list[str] = []
        raw_jobs = resp.data["jobs"]

        for item in raw_jobs:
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
            if len(records) >= query.page_size:
                break

        return DiscoveryPage(
            source_name=self.source_name,
            records=records,
            has_more=False,
            raw_count=len(raw_jobs),
            failed_count=failed,
            errors=errors,
        )
