from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from app.services.job_discovery.adapter import DiscoveryQuery, JobSourceError
from app.services.job_discovery.sources.greenhouse import GreenhouseBoardAdapter
from app.services.job_discovery.sources.lever import LeverPostingsAdapter

_RESERVED_SLUGS = frozenset(
    {
        "jobs", "careers", "about", "blog", "api", "embed", "v0", "v1",
        "search", "login", "signup", "support", "privacy", "terms", "postings",
    }
)
_VALID_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")

_GREENHOUSE_HOSTS = frozenset({"boards.greenhouse.io", "job-boards.greenhouse.io"})
_LEVER_HOSTS = frozenset({"jobs.lever.co", "jobs.eu.lever.co"})


@dataclass(frozen=True)
class DiscoveredATSBoard:
    """Candidate ATS platform + identifier extracted from a real URL."""

    platform: str  # greenhouse | lever
    board_id: str
    source_url: str


@dataclass(frozen=True)
class ATSVerificationResult:
    board: DiscoveredATSBoard
    verified: bool
    partial: bool = False
    error: str | None = None


def extract_ats_board_from_url(url: str) -> DiscoveredATSBoard | None:
    """Extract a conservative Greenhouse or Lever board identifier from an HTTPS URL."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return None
    host = parsed.hostname.lower().rstrip(".")
    segments = [seg.strip().lower() for seg in parsed.path.split("/") if seg.strip()]
    if not segments:
        return None

    candidate_id = segments[0]
    if candidate_id in _RESERVED_SLUGS or not _VALID_ID_RE.match(candidate_id):
        return None

    if host in _GREENHOUSE_HOSTS:
        return DiscoveredATSBoard(platform="greenhouse", board_id=candidate_id, source_url=url)
    if host in _LEVER_HOSTS:
        return DiscoveredATSBoard(platform="lever", board_id=candidate_id, source_url=url)
    return None


async def verify_ats_board(
    board: DiscoveredATSBoard,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ATSVerificationResult:
    """Verify a discovered board identifier against the official public ATS API."""
    query = DiscoveryQuery(page=1, page_size=5, timeout_seconds=10.0)
    try:
        if board.platform == "greenhouse":
            adapter = GreenhouseBoardAdapter(board.board_id, transport=transport)
        elif board.platform == "lever":
            adapter = LeverPostingsAdapter(board.board_id, transport=transport)
        else:
            return ATSVerificationResult(board=board, verified=False, error="unsupported_ats")
        await adapter.fetch_page(query)
        return ATSVerificationResult(board=board, verified=True)
    except JobSourceError as exc:
        msg = exc.message.lower()
        if "exceeded maximum allowed size" in msg:
            return ATSVerificationResult(
                board=board, verified=False, partial=True, error="response_exceeded_size_cap"
            )
        return ATSVerificationResult(board=board, verified=False, error=exc.message[:160])
    except Exception as exc:
        return ATSVerificationResult(board=board, verified=False, error=type(exc).__name__)
