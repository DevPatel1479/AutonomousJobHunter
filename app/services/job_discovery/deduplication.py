from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from app.models.enums import EmploymentType, WorkMode
from app.services.job_discovery.normalization import (
    canonical_company_key,
    normalize_location,
    normalize_url,
    normalize_whitespace,
)

DuplicateMatchReason = Literal[
    "source_external_id",
    "source_canonical_url",
    "conservative_fields",
    "none",
]


@dataclass(frozen=True)
class JobFingerprint:
    """Source-agnostic comparable snapshot used by pure duplicate detection."""

    source_name: str
    title: str
    company_name: str
    external_job_id: str | None = None
    canonical_url: str | None = None
    location: str | None = None
    work_mode: WorkMode = WorkMode.UNKNOWN
    employment_type: EmploymentType = EmploymentType.UNKNOWN
    description: str | None = None
    job_id: str | None = None


@dataclass(frozen=True)
class DeduplicationResult:
    """Conservative outcome of checking one job fingerprint against existing records."""

    is_duplicate: bool
    reason: DuplicateMatchReason
    matched_job_id: str | None = None
    cross_source_url_match_ids: list[str] = field(default_factory=list)


def compute_description_hash(description: str | None) -> str | None:
    """Compute SHA-256 over whitespace-normalized job description text."""
    normalized = normalize_whitespace(description)
    if not normalized:
        return None
    return hashlib.sha256(normalized.lower().encode("utf-8")).hexdigest()


def _safe_canonical_url(url: str | None) -> str | None:
    if not url:
        return None
    try:
        return normalize_url(url)
    except ValueError:
        return None


def _conservative_field_key(fp: JobFingerprint) -> tuple[str, ...] | None:
    """Build a strict comparison key ONLY when a non-empty description is available.

    Prevents merging distinct job openings that share title, company, and location
    without matching normalized descriptions.
    """
    desc_hash = compute_description_hash(fp.description)
    if desc_hash is None:
        return None

    title_key = (normalize_whitespace(fp.title) or "").lower()
    company_key = canonical_company_key(fp.company_name)
    location_key = (normalize_location(fp.location) or "").lower()
    if not title_key or not company_key:
        return None

    return (
        fp.source_name.strip().lower(),
        title_key,
        company_key,
        location_key,
        fp.work_mode.value,
        fp.employment_type.value,
        desc_hash,
    )


def find_duplicate_job(
    candidate: JobFingerprint,
    existing_jobs: Sequence[JobFingerprint],
) -> DeduplicationResult:
    """Conservatively detect duplicates using prioritized deterministic identifiers.

    Priority order:
    1. Exact (source_name, external_job_id) when external_job_id is present.
    2. Exact (source_name, canonical_url) when external_job_id cannot distinguish records.
    3. Conservative normalized fields (requiring matching source, title, company,
       location, work_mode, employment_type, AND exact normalized description hash).

    Cross-source matches sharing the same canonical URL are reported in
    `cross_source_url_match_ids` without being marked as duplicates, preserving
    source-specific provenance.
    """
    cand_source = candidate.source_name.strip().lower()
    cand_ext_id = (candidate.external_job_id or "").strip() or None
    cand_url = _safe_canonical_url(candidate.canonical_url)

    # Track cross-source identical canonical URLs purely for informational visibility.
    cross_source_url_matches: list[str] = []
    if cand_url is not None:
        for existing in existing_jobs:
            ex_source = existing.source_name.strip().lower()
            if ex_source == cand_source:
                continue
            ex_url = _safe_canonical_url(existing.canonical_url)
            if ex_url == cand_url and existing.job_id is not None:
                cross_source_url_matches.append(existing.job_id)

    # Rule 1: (source_name, external_job_id)
    if cand_ext_id is not None:
        for existing in existing_jobs:
            if existing.source_name.strip().lower() != cand_source:
                continue
            ex_ext_id = (existing.external_job_id or "").strip() or None
            if ex_ext_id == cand_ext_id:
                return DeduplicationResult(
                    is_duplicate=True,
                    reason="source_external_id",
                    matched_job_id=existing.job_id,
                    cross_source_url_match_ids=cross_source_url_matches,
                )

    # Rule 2: (source_name, canonical_url) when no conflicting external_job_id exists
    if cand_url is not None:
        for existing in existing_jobs:
            if existing.source_name.strip().lower() != cand_source:
                continue
            ex_ext_id = (existing.external_job_id or "").strip() or None
            if cand_ext_id is not None and ex_ext_id is not None and cand_ext_id != ex_ext_id:
                continue
            ex_url = _safe_canonical_url(existing.canonical_url)
            if ex_url == cand_url:
                return DeduplicationResult(
                    is_duplicate=True,
                    reason="source_canonical_url",
                    matched_job_id=existing.job_id,
                    cross_source_url_match_ids=cross_source_url_matches,
                )

    # Rule 3: Conservative normalized field comparison (requires description hash)
    cand_key = _conservative_field_key(candidate)
    if cand_key is not None:
        for existing in existing_jobs:
            if existing.source_name.strip().lower() != cand_source:
                continue
            ex_ext_id = (existing.external_job_id or "").strip() or None
            if cand_ext_id is not None and ex_ext_id is not None and cand_ext_id != ex_ext_id:
                continue
            ex_key = _conservative_field_key(existing)
            if ex_key is not None and ex_key == cand_key:
                return DeduplicationResult(
                    is_duplicate=True,
                    reason="conservative_fields",
                    matched_job_id=existing.job_id,
                    cross_source_url_match_ids=cross_source_url_matches,
                )

    return DeduplicationResult(
        is_duplicate=False,
        reason="none",
        matched_job_id=None,
        cross_source_url_match_ids=cross_source_url_matches,
    )
