from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import CompanyVerificationStatus, DiscoveredCompany
from app.services.job_discovery.ats_discovery import DiscoveredATSBoard, extract_ats_board_from_url
from app.services.job_discovery.normalization import canonical_company_key, normalize_url
from app.services.job_discovery.search_provider import DiscoveredSearchResult

_CAREER_PATH_RE = re.compile(r"/(?:careers?|jobs?|positions?|openings?|join-us)(?:/|$)", re.IGNORECASE)
_SEARCH_HOSTS = frozenset({"google.com", "www.google.com", "bing.com", "duckduckgo.com", "search.yahoo.com"})


@dataclass(frozen=True)
class SearchResultClassification:
    """Deterministic classification of one search hit prior to fetching."""

    kind: str  # ats_board | job_listing | career_page | search_page | unrelated
    company_name: str | None
    official_website: str | None
    career_page_url: str | None
    ats_board: DiscoveredATSBoard | None
    evidence: str


class _ATSLinkExtractor(HTMLParser):
    """Extract outbound ATS/job links safely from untrusted career-page HTML."""

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, val in attrs:
            if key.lower() == "href" and val:
                joined = urljoin(self.base_url, val.strip())
                if joined.startswith("https://"):
                    self.links.append(joined)


def extract_ats_links_from_html(html: str, base_url: str) -> list[DiscoveredATSBoard]:
    """Scan a company career page for verified-pattern Greenhouse/Lever board links."""
    parser = _ATSLinkExtractor(base_url)
    parser.feed(html or "")
    seen: set[tuple[str, str]] = set()
    boards: list[DiscoveredATSBoard] = []
    for link in parser.links:
        board = extract_ats_board_from_url(link)
        if board is None:
            continue
        key = (board.platform, board.board_id)
        if key not in seen:
            seen.add(key)
            boards.append(board)
    return boards


def _company_name_from_host(host: str) -> str | None:
    cleaned = host.lower().removeprefix("www.").removeprefix("careers.").removeprefix("jobs.")
    label = cleaned.split(".", 1)[0].strip("-_")
    if len(label) < 2 or label in {"greenhouse", "lever", "workday"}:
        return None
    return label.replace("-", " ").title()


def classify_search_result(hit: DiscoveredSearchResult) -> SearchResultClassification:
    """Classify a search result conservatively without fabricating company identity."""
    parsed = urlparse(hit.url)
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or host in _SEARCH_HOSTS:
        return SearchResultClassification(
            kind="search_page",
            company_name=None,
            official_website=None,
            career_page_url=None,
            ats_board=None,
            evidence="Search-engine result host skipped.",
        )

    ats_board = extract_ats_board_from_url(hit.url)
    if ats_board is not None:
        name = ats_board.board_id.replace("-", " ").replace("_", " ").title()
        return SearchResultClassification(
            kind="ats_board",
            company_name=name,
            official_website=None,
            career_page_url=hit.url,
            ats_board=ats_board,
            evidence=f"Detected {ats_board.platform} board URL pattern ({ats_board.board_id}).",
        )

    official = f"https://{host}"
    path = parsed.path or ""
    if _CAREER_PATH_RE.search(path):
        is_deep = len([p for p in path.split("/") if p]) >= 2
        return SearchResultClassification(
            kind="job_listing" if is_deep else "career_page",
            company_name=_company_name_from_host(host),
            official_website=official,
            career_page_url=hit.url if not is_deep else None,
            ats_board=None,
            evidence=f"Matched career/jobs URL path on {host}.",
        )

    return SearchResultClassification(
        kind="unrelated",
        company_name=None,
        official_website=official,
        career_page_url=None,
        ats_board=None,
        evidence="URL did not match known ATS, career, or job-listing patterns.",
    )


def upsert_discovered_company(
    db: Session,
    *,
    name: str,
    official_website: str | None = None,
    career_page_url: str | None = None,
    ats_platform: str | None = None,
    ats_board_id: str | None = None,
    discovery_source_url: str | None = None,
    evidence: str | None = None,
    status: CompanyVerificationStatus = CompanyVerificationStatus.DISCOVERED,
    last_error: str | None = None,
) -> tuple[DiscoveredCompany, bool]:
    """Persist a discovered company deduplicating strictly by ATS board or exact URL/name.

    Never merges two different companies merely because their names look similar.
    """
    norm_name = canonical_company_key(name) or name.strip().lower()
    canon_career = normalize_url(career_page_url) if career_page_url else None
    canon_site = normalize_url(official_website) if official_website else None

    existing: DiscoveredCompany | None = None
    if ats_platform and ats_board_id:
        existing = db.scalar(
            select(DiscoveredCompany).where(
                DiscoveredCompany.ats_platform == ats_platform.lower(),
                DiscoveredCompany.ats_board_id == ats_board_id.lower(),
            )
        )
    if existing is None and canon_career:
        existing = db.scalar(
            select(DiscoveredCompany).where(
                DiscoveredCompany.career_page_url == canon_career,
            )
        )
    if existing is None and canon_site:
        existing = db.scalar(
            select(DiscoveredCompany).where(
                DiscoveredCompany.normalized_name == norm_name,
                DiscoveredCompany.official_website == canon_site,
            )
        )

    now = datetime.now(timezone.utc)
    if existing is not None:
        if ats_platform and ats_board_id and not existing.ats_board_id:
            existing.ats_platform = ats_platform.lower()
            existing.ats_board_id = ats_board_id.lower()
        if canon_career and not existing.career_page_url:
            existing.career_page_url = canon_career
        if status is CompanyVerificationStatus.VERIFIED:
            existing.verification_status = status
            existing.last_verified_at = now
            existing.last_error = None
        elif last_error:
            existing.last_error = last_error[:255]
        db.commit()
        db.refresh(existing)
        return (existing, False)

    company = DiscoveredCompany(
        name=name.strip()[:255],
        normalized_name=norm_name[:255],
        official_website=canon_site,
        career_page_url=canon_career,
        ats_platform=ats_platform.lower() if ats_platform else None,
        ats_board_id=ats_board_id.lower() if ats_board_id else None,
        discovery_source_url=discovery_source_url,
        discovery_evidence=(evidence or "")[:500] or None,
        verification_status=status,
        last_verified_at=now if status is CompanyVerificationStatus.VERIFIED else None,
        last_error=last_error[:255] if last_error else None,
    )
    try:
        db.add(company)
        db.commit()
        db.refresh(company)
        return (company, True)
    except IntegrityError:
        db.rollback()
        existing = db.scalar(
            select(DiscoveredCompany).where(
                DiscoveredCompany.ats_platform == (ats_platform or "").lower(),
                DiscoveredCompany.ats_board_id == (ats_board_id or "").lower(),
            )
        )
        if existing is not None:
            return (existing, False)
        raise
