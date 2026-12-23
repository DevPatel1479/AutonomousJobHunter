from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse

from app.models.enums import JobVerificationStatus
from app.schemas.job import NormalizedJobRecord

_SUSPICIOUS_CLAIM_RE = re.compile(
    r"(?:pay (?:a )?(?:registration|training|equipment) fee|"
    r"guaranteed \$?\d+[,\d]*\s*(?:per day|weekly)|"
    r"wire transfer|crypto(?:currency)? payment required|"
    r"whatsapp only.{0,30}instant hire)",
    re.IGNORECASE,
)

_TRUSTED_ATS_SUFFIXES = (
    "greenhouse.io",
    "lever.co",
    "jobicy.com",
    "ashbyhq.com",
    "workdayjobs.com",
    "myworkdayjobs.com",
    "smartrecruiters.com",
)


@dataclass(frozen=True)
class JobVerificationResult:
    """Credibility and completeness assessment for one extracted job."""

    status: JobVerificationStatus
    reasons: list[str] = field(default_factory=list)
    is_credible_source: bool = False


def verify_job_record(
    record: NormalizedJobRecord | None,
    *,
    extraction_confidence: float = 0.0,
    suspicious_flags: list[str] | None = None,
    redirected_hosts: tuple[str, ...] = (),
    now: datetime | None = None,
) -> JobVerificationResult:
    """Evaluate whether a discovered posting is credible, current, and safe."""
    current = now or datetime.now(timezone.utc)
    if record is None:
        return JobVerificationResult(
            status=JobVerificationStatus.REJECTED,
            reasons=["Page did not contain identifiable job posting data."],
        )

    reasons: list[str] = list(suspicious_flags or [])
    if record.expires_at is not None:
        exp = (
            record.expires_at
            if record.expires_at.tzinfo is not None
            else record.expires_at.replace(tzinfo=timezone.utc)
        )
        if exp < current:
            return JobVerificationResult(
                status=JobVerificationStatus.EXPIRED,
                reasons=["Posting expiration date is in the past."],
            )

    text_blob = f"{record.title} {record.description or ''}"
    if _SUSPICIOUS_CLAIM_RE.search(text_blob):
        reasons.append("suspicious_payment_or_scam_claim")
        return JobVerificationResult(
            status=JobVerificationStatus.REJECTED,
            reasons=reasons,
        )

    if suspicious_flags and "prompt_injection_pattern_detected" in suspicious_flags:
        return JobVerificationResult(
            status=JobVerificationStatus.NEEDS_REVIEW,
            reasons=reasons,
        )

    if not record.original_url or not record.original_url.startswith("https://"):
        reasons.append("missing_or_insecure_application_url")
        return JobVerificationResult(
            status=JobVerificationStatus.NEEDS_REVIEW,
            reasons=reasons,
        )

    host = (urlparse(record.original_url).hostname or "").lower()
    is_ats = any(host == s or host.endswith(f".{s}") for s in _TRUSTED_ATS_SUFFIXES)

    # Check if redirects crossed into unrelated domains unexpectedly
    if redirected_hosts and any(
        not (rh == host or rh.endswith(f".{host}") or host.endswith(f".{rh}"))
        for rh in redirected_hosts
    ):
        reasons.append("cross_domain_redirect_detected")
        return JobVerificationResult(
            status=JobVerificationStatus.NEEDS_REVIEW,
            reasons=reasons,
            is_credible_source=is_ats,
        )

    if not record.company_name.strip() or len(record.title.strip()) < 3:
        reasons.append("incomplete_company_or_title")
        return JobVerificationResult(
            status=JobVerificationStatus.NEEDS_REVIEW,
            reasons=reasons,
            is_credible_source=is_ats,
        )

    if extraction_confidence >= 0.75 and (is_ats or bool(record.description)):
        return JobVerificationResult(
            status=JobVerificationStatus.VERIFIED,
            reasons=reasons,
            is_credible_source=is_ats,
        )

    reasons.append("lower_extraction_confidence")
    return JobVerificationResult(
        status=JobVerificationStatus.EXTRACTED if extraction_confidence >= 0.5 else JobVerificationStatus.NEEDS_REVIEW,
        reasons=reasons,
        is_credible_source=is_ats,
    )
