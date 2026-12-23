from __future__ import annotations

import hashlib
import logging
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import (
    ApprovalStatus,
    Candidate,
    CandidateMemory,
    MemorySource,
    ResumeVersion,
)
from app.schemas.profile import (
    CandidateProfileExtraction,
    CertaintyLevel,
)
from app.services.profile_extraction import extract_candidate_profile
from app.services.resume_extraction import ResumeExtractionError

logger = logging.getLogger(__name__)

# Supported memory categories.
CATEGORY_SKILLS = "skills"
CATEGORY_EDUCATION = "education"
CATEGORY_EXPERIENCE = "experience"
CATEGORY_PROJECTS = "projects"
CATEGORY_CERTIFICATIONS = "certifications"
CATEGORY_CAREER_PREFERENCES = "career_preferences"
CATEGORY_LOCATION_PREFERENCES = "location_preferences"
CATEGORY_PROFESSIONAL_DETAILS = "professional_details"

SUPPORTED_CATEGORIES: frozenset[str] = frozenset(
    {
        CATEGORY_SKILLS,
        CATEGORY_EDUCATION,
        CATEGORY_EXPERIENCE,
        CATEGORY_PROJECTS,
        CATEGORY_CERTIFICATIONS,
        CATEGORY_CAREER_PREFERENCES,
        CATEGORY_LOCATION_PREFERENCES,
        CATEGORY_PROFESSIONAL_DETAILS,
    }
)

_CERTAINTY_CONFIDENCE: dict[CertaintyLevel, float] = {
    "high": 0.9,
    "medium": 0.75,
    "low": 0.5,
}
_SOURCE_AUTHORITY_RANK: dict[MemorySource, int] = {
    MemorySource.USER_INPUT: 4,
    MemorySource.RESUME: 3,
    MemorySource.APPLICATION: 2,
    MemorySource.INFERRED: 1,
}
_STATUS_AUTHORITY_RANK: dict[ApprovalStatus, int] = {
    ApprovalStatus.APPROVED: 2,
    ApprovalStatus.PENDING: 1,
    ApprovalStatus.REJECTED: 0,
}

_MAX_KEY_LEN = 150
_MAX_SOURCE_REF_LEN = 255
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SPACE_RE = re.compile(r"\s+")


class CandidateMemoryError(Exception):
    """Base error for CandidateMemory service operations."""

    status_code: int = 400

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class CandidateNotFoundError(CandidateMemoryError):
    status_code = 404


class ResumeVersionNotFoundError(CandidateMemoryError):
    status_code = 404


class MemoryNotFoundError(CandidateMemoryError):
    status_code = 404


class InvalidMemoryTransitionError(CandidateMemoryError):
    status_code = 409


class MemoryExtractionInputError(CandidateMemoryError):
    status_code = 422


class MemoryPersistenceError(CandidateMemoryError):
    status_code = 500


@dataclass(frozen=True)
class MemoryProposal:
    """Unsaved memory proposal derived deterministically from extracted resume data."""

    category: str
    memory_key: str
    value: str
    source_type: MemorySource
    source_reference: str
    confidence: float


@dataclass(frozen=True)
class MemoryConflictGroup:
    """Group of non-rejected memories sharing (category, memory_key) with differing values."""

    category: str
    memory_key: str
    highest_authority_memory_id: uuid.UUID
    authority_note: str
    memories: list[CandidateMemory]


@dataclass(frozen=True)
class MemoryProposalResult:
    """Summary returned after persisting non-duplicate pending proposals."""

    candidate_id: uuid.UUID
    resume_version_id: uuid.UUID
    version_number: int
    created_memories: list[CandidateMemory]
    skipped_duplicate_count: int
    conflicts: list[MemoryConflictGroup]


def _normalize_value(value: str) -> str:
    """Canonicalize value text for duplicate and conflict comparison."""
    collapsed = _SPACE_RE.sub(" ", value).strip().lower()
    return collapsed.rstrip(".")


def _slugify_key(raw: str, *, fallback_seed: str = "") -> str:
    """Build a bounded, deterministic memory_key slug (<= 150 chars)."""
    slug = _SLUG_RE.sub("_", raw.lower()).strip("_")
    if not slug:
        digest = hashlib.sha256(fallback_seed.encode("utf-8")).hexdigest()[:12]
        return f"entry_{digest}"

    if len(slug) <= _MAX_KEY_LEN:
        return slug

    digest = hashlib.sha256(slug.encode("utf-8")).hexdigest()[:10]
    prefix_len = _MAX_KEY_LEN - len(digest) - 1
    return f"{slug[:prefix_len].rstrip('_')}_{digest}"


def _build_source_reference(
    version_number: int,
    section: str,
    snippet: str | None = None,
) -> str:
    """Format a bounded provenance reference traceable to resume version and section."""
    base = f"resume:v{version_number}:{section}"
    if not snippet:
        return base[:_MAX_SOURCE_REF_LEN]

    compact = _SPACE_RE.sub(" ", snippet).strip()
    ref = f"{base} | {compact}"
    if len(ref) <= _MAX_SOURCE_REF_LEN:
        return ref
    return ref[: _MAX_SOURCE_REF_LEN - 3] + "..."


def _authority_sort_key(memory: CandidateMemory) -> tuple[int, int, float]:
    return (
        _STATUS_AUTHORITY_RANK.get(memory.approval_status, 0),
        _SOURCE_AUTHORITY_RANK.get(memory.source_type, 0),
        memory.confidence,
    )


def _describe_authority(memories: list[CandidateMemory]) -> tuple[CandidateMemory, str]:
    winner = max(memories, key=_authority_sort_key)
    if (
        winner.approval_status is ApprovalStatus.APPROVED
        and winner.source_type is MemorySource.USER_INPUT
    ):
        note = (
            "Approved user-confirmed memory takes precedence over resume proposals "
            "until manually reviewed."
        )
    elif winner.approval_status is ApprovalStatus.APPROVED:
        note = (
            "Existing approved memory is preserved and takes precedence over "
            "pending proposals until manually reviewed."
        )
    else:
        note = (
            "Multiple pending values exist for this key; human approval or "
            "rejection is required to resolve the conflict."
        )
    return winner, note


def build_memory_proposals(
    profile: CandidateProfileExtraction,
    version_number: int,
) -> list[MemoryProposal]:
    """Convert a structured profile extraction into deterministic MemoryProposals.

    Pure function: never accesses the database, never approves records, and
    never invents missing facts.
    """
    proposals: list[MemoryProposal] = []
    seen_proposal_keys: set[tuple[str, str, str]] = set()

    def _add(
        *,
        category: str,
        memory_key: str,
        value: str,
        section: str,
        source_text: str | None,
        confidence: float,
    ) -> None:
        cleaned_value = _SPACE_RE.sub(" ", value).strip()
        if not cleaned_value:
            return
        dedup_tuple = (category, memory_key, _normalize_value(cleaned_value))
        if dedup_tuple in seen_proposal_keys:
            return
        seen_proposal_keys.add(dedup_tuple)
        proposals.append(
            MemoryProposal(
                category=category,
                memory_key=memory_key,
                value=cleaned_value,
                source_type=MemorySource.RESUME,
                source_reference=_build_source_reference(
                    version_number,
                    section,
                    source_text,
                ),
                confidence=confidence,
            )
        )

    # Scalar professional details
    scalar_map = (
        ("full_name", CATEGORY_PROFESSIONAL_DETAILS, profile.full_name),
        ("email", CATEGORY_PROFESSIONAL_DETAILS, profile.email),
        ("phone", CATEGORY_PROFESSIONAL_DETAILS, profile.phone),
        ("headline", CATEGORY_PROFESSIONAL_DETAILS, profile.headline),
        ("summary", CATEGORY_PROFESSIONAL_DETAILS, profile.summary),
        ("current_location", CATEGORY_LOCATION_PREFERENCES, profile.location),
    )
    for memory_key, category, field in scalar_map:
        if field is not None:
            _add(
                category=category,
                memory_key=memory_key,
                value=field.value,
                section=field.source_section,
                source_text=field.source_text,
                confidence=_CERTAINTY_CONFIDENCE[field.certainty],
            )

    # Atomic skills
    for skill in profile.skills:
        _add(
            category=CATEGORY_SKILLS,
            memory_key=_slugify_key(skill, fallback_seed=skill),
            value=skill,
            section="skills",
            source_text=skill,
            confidence=0.85,
        )

    # Education entries
    for edu in profile.education:
        key_seed = " ".join(p for p in (edu.degree, edu.institution) if p)
        parts = [p for p in (edu.degree, edu.institution, edu.date_range) if p]
        value = " | ".join(parts) if parts else edu.source_text
        confidence = 0.85 if (edu.degree and edu.institution) else 0.65
        _add(
            category=CATEGORY_EDUCATION,
            memory_key=_slugify_key(key_seed, fallback_seed=edu.source_text),
            value=value,
            section=edu.source_section,
            source_text=edu.source_text,
            confidence=confidence,
        )

    # Work experience entries
    for exp in profile.experience:
        key_seed = " ".join(p for p in (exp.title, exp.company) if p)
        parts = [p for p in (exp.title, exp.company, exp.location, exp.date_range) if p]
        value = " | ".join(parts) if parts else exp.source_text
        confidence = 0.85 if (exp.title and exp.company) else 0.65
        _add(
            category=CATEGORY_EXPERIENCE,
            memory_key=_slugify_key(key_seed, fallback_seed=exp.source_text),
            value=value,
            section=exp.source_section,
            source_text=exp.source_text,
            confidence=confidence,
        )

    # Project entries
    for proj in profile.projects:
        parts = [p for p in (proj.name, proj.date_range) if p]
        if proj.technologies:
            parts.append(", ".join(proj.technologies))
        value = " | ".join(parts) if parts else proj.source_text
        confidence = 0.8 if proj.name else 0.6
        _add(
            category=CATEGORY_PROJECTS,
            memory_key=_slugify_key(proj.name or "", fallback_seed=proj.source_text),
            value=value,
            section=proj.source_section,
            source_text=proj.source_text,
            confidence=confidence,
        )

    # Certification entries
    for cert in profile.certifications:
        parts = [p for p in (cert.name, cert.issuer, cert.date) if p]
        value = " | ".join(parts)
        confidence = 0.85 if (cert.issuer or cert.date) else 0.7
        _add(
            category=CATEGORY_CERTIFICATIONS,
            memory_key=_slugify_key(cert.name, fallback_seed=cert.source_text),
            value=value,
            section=cert.source_section,
            source_text=cert.source_text,
            confidence=confidence,
        )

    return proposals


def _build_conflict_groups(memories: list[CandidateMemory]) -> list[MemoryConflictGroup]:
    """Identify (category, memory_key) groups with 2+ distinct active values."""
    grouped: dict[tuple[str, str], list[CandidateMemory]] = defaultdict(list)
    for memory in memories:
        if memory.approval_status is ApprovalStatus.REJECTED:
            continue
        grouped[(memory.category, memory.memory_key)].append(memory)

    conflicts: list[MemoryConflictGroup] = []
    for (category, memory_key), group in sorted(grouped.items()):
        distinct_values = {_normalize_value(item.value) for item in group}
        if len(distinct_values) <= 1:
            continue
        ordered = sorted(
            group,
            key=lambda m: (*_authority_sort_key(m), m.created_at),
            reverse=True,
        )
        winner, note = _describe_authority(ordered)
        conflicts.append(
            MemoryConflictGroup(
                category=category,
                memory_key=memory_key,
                highest_authority_memory_id=winner.id,
                authority_note=note,
                memories=ordered,
            )
        )
    return conflicts


def propose_memories_from_resume(
    db: Session,
    resume_version_id: uuid.UUID,
) -> MemoryProposalResult:
    """Extract profile facts from a ResumeVersion and persist pending proposals.

    Idempotent for the same extracted content: exact duplicate values (including
    previously rejected ones) are skipped. Differing values for the same
    (category, memory_key) are created as pending proposals and surfaced as
    conflicts without ever modifying existing approved memories.
    """
    resume_version = db.get(ResumeVersion, resume_version_id)
    if resume_version is None:
        raise ResumeVersionNotFoundError("Resume version not found.")

    try:
        profile = extract_candidate_profile(resume_version.raw_text)
    except ResumeExtractionError as exc:
        raise MemoryExtractionInputError(exc.message) from exc

    proposals = build_memory_proposals(profile, resume_version.version_number)

    existing_memories = list(
        db.scalars(
            select(CandidateMemory).where(
                CandidateMemory.candidate_id == resume_version.candidate_id
            )
        ).all()
    )
    existing_exact_keys = {
        (mem.category, mem.memory_key, _normalize_value(mem.value))
        for mem in existing_memories
    }

    created_memories: list[CandidateMemory] = []
    skipped_duplicates = 0

    for proposal in proposals:
        exact_key = (
            proposal.category,
            proposal.memory_key,
            _normalize_value(proposal.value),
        )
        if exact_key in existing_exact_keys:
            skipped_duplicates += 1
            continue

        memory = CandidateMemory(
            candidate_id=resume_version.candidate_id,
            resume_version_id=resume_version.id,
            category=proposal.category,
            memory_key=proposal.memory_key,
            value=proposal.value,
            source_type=proposal.source_type,
            source_reference=proposal.source_reference,
            confidence=proposal.confidence,
            approval_status=ApprovalStatus.PENDING,
        )
        db.add(memory)
        created_memories.append(memory)
        existing_exact_keys.add(exact_key)

    try:
        if created_memories:
            db.flush()
            created_ids = [mem.id for mem in created_memories]
            db.commit()
            created_memories = list(
                db.scalars(
                    select(CandidateMemory).where(CandidateMemory.id.in_(created_ids))
                ).all()
            )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to persist memory proposals: %s", type(exc).__name__)
        raise MemoryPersistenceError(
            "Failed to save candidate memory proposals."
        ) from exc

    all_memories = existing_memories + created_memories
    conflicts = _build_conflict_groups(all_memories)

    return MemoryProposalResult(
        candidate_id=resume_version.candidate_id,
        resume_version_id=resume_version.id,
        version_number=resume_version.version_number,
        created_memories=created_memories,
        skipped_duplicate_count=skipped_duplicates,
        conflicts=conflicts,
    )


def list_candidate_memories(
    db: Session,
    candidate_id: uuid.UUID,
    *,
    category: str | None = None,
    approval_status: ApprovalStatus | None = None,
    resume_version_id: uuid.UUID | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[CandidateMemory]:
    """List memories for an existing candidate with optional filters and pagination."""
    if db.get(Candidate, candidate_id) is None:
        raise CandidateNotFoundError("Candidate not found.")

    stmt = select(CandidateMemory).where(CandidateMemory.candidate_id == candidate_id)
    if category is not None:
        stmt = stmt.where(CandidateMemory.category == category)
    if approval_status is not None:
        stmt = stmt.where(CandidateMemory.approval_status == approval_status)
    if resume_version_id is not None:
        stmt = stmt.where(CandidateMemory.resume_version_id == resume_version_id)

    stmt = (
        stmt.order_by(
            CandidateMemory.category.asc(),
            CandidateMemory.memory_key.asc(),
            CandidateMemory.created_at.desc(),
            CandidateMemory.id.asc(),
        )
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(stmt).all())


def detect_memory_conflicts(
    db: Session,
    candidate_id: uuid.UUID,
) -> list[MemoryConflictGroup]:
    """Return all unresolved memory conflicts for an existing candidate."""
    if db.get(Candidate, candidate_id) is None:
        raise CandidateNotFoundError("Candidate not found.")

    memories = list(
        db.scalars(
            select(CandidateMemory).where(CandidateMemory.candidate_id == candidate_id)
        ).all()
    )
    return _build_conflict_groups(memories)


def _transition_memory_status(
    db: Session,
    memory_id: uuid.UUID,
    target_status: ApprovalStatus,
    *,
    candidate_id: uuid.UUID | None = None,
) -> CandidateMemory:
    stmt = (
        update(CandidateMemory)
        .where(
            CandidateMemory.id == memory_id,
            CandidateMemory.approval_status == ApprovalStatus.PENDING,
        )
        .values(approval_status=target_status)
    )
    if candidate_id is not None:
        stmt = stmt.where(CandidateMemory.candidate_id == candidate_id)

    try:
        result = db.execute(stmt)
        if result.rowcount != 1:
            db.rollback()
            existing = db.get(CandidateMemory, memory_id)
            if existing is None or (
                candidate_id is not None and existing.candidate_id != candidate_id
            ):
                raise MemoryNotFoundError("Candidate memory not found.")
            raise InvalidMemoryTransitionError(
                f"Only pending memories can be transitioned to '{target_status.value}'."
            )
        db.commit()
        refreshed = db.get(CandidateMemory, memory_id, populate_existing=True)
        assert refreshed is not None
        return refreshed
    except (MemoryNotFoundError, InvalidMemoryTransitionError):
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to update memory approval status: %s", type(exc).__name__)
        raise MemoryPersistenceError(
            "Failed to update candidate memory status."
        ) from exc


def approve_memory(
    db: Session,
    memory_id: uuid.UUID,
    *,
    candidate_id: uuid.UUID | None = None,
) -> CandidateMemory:
    """Approve a pending CandidateMemory without deleting or altering other records."""
    return _transition_memory_status(
        db,
        memory_id,
        ApprovalStatus.APPROVED,
        candidate_id=candidate_id,
    )


def reject_memory(
    db: Session,
    memory_id: uuid.UUID,
    *,
    candidate_id: uuid.UUID | None = None,
) -> CandidateMemory:
    """Reject a pending CandidateMemory while preserving its provenance history."""
    return _transition_memory_status(
        db,
        memory_id,
        ApprovalStatus.REJECTED,
        candidate_id=candidate_id,
    )
