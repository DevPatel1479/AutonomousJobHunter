from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from html.parser import HTMLParser
from typing import Any

from app.schemas.job import NormalizedJobRecord
from app.services.job_discovery.normalization import (
    normalize_company_name,
    normalize_description,
    normalize_employment_type,
    normalize_location,
    normalize_title,
    normalize_url,
    normalize_work_mode,
)

# Conservative detection of prompt-injection attempts inside untrusted web pages.
_PROMPT_INJECTION_RE = re.compile(
    r"(?:ignore (?:all |previous |prior )?instructions|"
    r"system prompt|reveal (?:your |the )?(?:secrets?|api key|password|env)|"
    r"disregard (?:all |previous )?rules)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedJobResult:
    """Structured extraction result with provenance, confidence, and safety flags."""

    record: NormalizedJobRecord | None
    extraction_method: str  # json_ld | html_meta | main_text | none
    extraction_confidence: float
    missing_fields: list[str] = field(default_factory=list)
    suspicious_flags: list[str] = field(default_factory=list)
    apply_url: str | None = None
    discovery_url: str = ""


class _SafeJobHTMLParser(HTMLParser):
    """Stdlib HTML parser capturing JSON-LD scripts, meta tags, and visible text only."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.json_ld_blocks: list[str] = []
        self.meta: dict[str, str] = {}
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self._in_json_ld = False
        self._in_title = False
        self._skip_depth = 0
        self._ld_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "script":
            if attr_map.get("type", "").strip().lower() == "application/ld+json":
                self._in_json_ld = True
                self._ld_buf = []
            else:
                self._skip_depth += 1
        elif t in {"style", "noscript", "svg"}:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").strip().lower()
            val = attr_map.get("content", "").strip()
            if key and val:
                self.meta[key] = val

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script":
            if self._in_json_ld:
                self._in_json_ld = False
                self.json_ld_blocks.append("".join(self._ld_buf))
            elif self._skip_depth > 0:
                self._skip_depth -= 1
        elif t in {"style", "noscript", "svg"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_json_ld:
            self._ld_buf.append(data)
            return
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        cleaned = data.strip()
        if cleaned:
            self.text_parts.append(cleaned)


def _find_job_posting_ld(raw_blocks: list[str]) -> dict[str, Any] | None:
    def _scan(node: Any) -> dict[str, Any] | None:
        if isinstance(node, dict):
            node_type = node.get("@type")
            types = node_type if isinstance(node_type, list) else [node_type]
            if any(str(x).lower() == "jobposting" for x in types if x):
                return node
            graph = node.get("@graph")
            if isinstance(graph, list):
                return _scan(graph)
        elif isinstance(node, list):
            for item in node:
                found = _scan(item)
                if found is not None:
                    return found
        return None

    for block in raw_blocks:
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        found = _scan(parsed)
        if found is not None:
            return found
    return None


def _parse_iso_dt(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _extract_ld_location(ld: dict[str, Any]) -> str | None:
    loc = ld.get("jobLocation")
    if isinstance(loc, list) and loc:
        loc = loc[0]
    if isinstance(loc, dict):
        addr = loc.get("address")
        if isinstance(addr, dict):
            parts = [
                str(addr.get(k) or "").strip()
                for k in ("addressLocality", "addressRegion", "addressCountry")
            ]
            joined = ", ".join(p for p in parts if p)
            if joined:
                return normalize_location(joined)
        if isinstance(addr, str):
            return normalize_location(addr)
    return None


def _extract_ld_salary(ld: dict[str, Any]) -> tuple[Decimal | None, Decimal | None, str | None]:
    bs = ld.get("baseSalary")
    if not isinstance(bs, dict):
        return (None, None, None)
    currency = str(bs.get("currency") or "").strip().upper()[:3] or None
    val = bs.get("value")
    if isinstance(val, dict):
        lo = val.get("minValue")
        hi = val.get("maxValue")
        try:
            lo_d = Decimal(str(lo)) if lo is not None else None
            hi_d = Decimal(str(hi)) if hi is not None else None
            if lo_d is not None and hi_d is not None and lo_d > hi_d:
                lo_d, hi_d = hi_d, lo_d
            return (lo_d, hi_d, currency if (lo_d is not None or hi_d is not None) else None)
        except Exception:
            return (None, None, None)
    return (None, None, None)


def _missing_fields_for(rec: NormalizedJobRecord) -> list[str]:
    missing: list[str] = []
    if not rec.description:
        missing.append("description")
    if not rec.location:
        missing.append("location")
    if not rec.required_skills:
        missing.append("required_skills")
    if rec.salary_min is None and rec.salary_max is None:
        missing.append("salary")
    if rec.experience_min is None and rec.experience_max is None:
        missing.append("experience")
    if rec.published_at is None:
        missing.append("published_at")
    return missing


def extract_job_from_html(
    html: str,
    *,
    source_url: str,
    source_name: str = "web_page",
) -> ExtractedJobResult:
    """Deterministically extract a job posting from untrusted HTML (zero JS execution).

    Priority: (1) JSON-LD JobPosting -> (2) HTML meta -> (3) visible main text.
    Never invents missing salaries, experience requirements, company names, or dates.
    """
    parser = _SafeJobHTMLParser()
    parser.feed(html or "")
    visible_text = " ".join(parser.text_parts)
    suspicious: list[str] = []
    if _PROMPT_INJECTION_RE.search(visible_text):
        suspicious.append("prompt_injection_pattern_detected")

    ld = _find_job_posting_ld(parser.json_ld_blocks)
    if ld is not None:
        title = normalize_title(str(ld.get("title") or ""))
        org = ld.get("hiringOrganization")
        company = normalize_company_name(
            str(org.get("name") if isinstance(org, dict) else org or "")
        )
        if title and company:
            sal_min, sal_max, sal_cur = _extract_ld_salary(ld)
            desc = normalize_description(str(ld.get("description") or ""))
            loc = _extract_ld_location(ld)
            jloc_type = str(ld.get("jobLocationType") or "")
            work_mode = normalize_work_mode(jloc_type)
            if work_mode.value == "unknown":
                work_mode = normalize_work_mode(f"{loc or ''} {title}")
            emp_raw = ld.get("employmentType")
            emp_str = " ".join(emp_raw) if isinstance(emp_raw, list) else str(emp_raw or "")
            apply_url = str(ld.get("url") or source_url)
            rec = NormalizedJobRecord(
                title=title,
                company_name=company,
                location=loc,
                work_mode=work_mode,
                employment_type=normalize_employment_type(emp_str) if emp_str.strip() else normalize_employment_type(title),
                description=desc,
                salary_min=sal_min,
                salary_max=sal_max,
                salary_currency=sal_cur,
                original_url=source_url,
                canonical_url=normalize_url(apply_url) or normalize_url(source_url),
                source_name=source_name,
                published_at=_parse_iso_dt(ld.get("datePosted")),
                expires_at=_parse_iso_dt(ld.get("validThrough")),
            )
            return ExtractedJobResult(
                record=rec,
                extraction_method="json_ld",
                extraction_confidence=0.92 if desc else 0.78,
                missing_fields=_missing_fields_for(rec),
                suspicious_flags=suspicious,
                apply_url=apply_url,
                discovery_url=source_url,
            )

    # 2. HTML meta tag fallback
    meta_title = normalize_title(parser.meta.get("og:title") or "".join(parser.title_parts))
    meta_desc = normalize_description(
        parser.meta.get("og:description") or parser.meta.get("description") or ""
    )
    meta_company = normalize_company_name(parser.meta.get("og:site_name") or "")
    if meta_title and meta_company and (meta_desc or len(visible_text) >= 120):
        rec = NormalizedJobRecord(
            title=meta_title,
            company_name=meta_company,
            description=meta_desc or normalize_description(visible_text[:4000]),
            work_mode=normalize_work_mode(f"{meta_title} {meta_desc or ''}"),
            employment_type=normalize_employment_type(meta_title),
            original_url=source_url,
            canonical_url=normalize_url(source_url),
            source_name=source_name,
        )
        return ExtractedJobResult(
            record=rec,
            extraction_method="html_meta",
            extraction_confidence=0.62,
            missing_fields=_missing_fields_for(rec),
            suspicious_flags=suspicious,
            apply_url=source_url,
            discovery_url=source_url,
        )

    return ExtractedJobResult(
        record=None,
        extraction_method="none",
        extraction_confidence=0.0,
        missing_fields=["title", "company_name", "description"],
        suspicious_flags=suspicious,
        apply_url=None,
        discovery_url=source_url,
    )
