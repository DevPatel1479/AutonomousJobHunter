from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, joinedload, selectinload

from app.models import (
    ApprovalStatus,
    Candidate,
    CandidateJobMatch,
    EmploymentType,
    Job,
    JobStatus,
    MatchCategory,
    ResumeVersion,
    WorkMode,
)
from app.schemas.profile import CandidateProfileExtraction
from app.services.candidate_memory import (
    CATEGORY_CAREER_PREFERENCES,
    CATEGORY_EDUCATION,
    CATEGORY_EXPERIENCE,
    CATEGORY_LOCATION_PREFERENCES,
    CATEGORY_PROFESSIONAL_DETAILS,
    CATEGORY_PROJECTS,
    CATEGORY_SKILLS,
)
from app.services.job_matching.config import DEFAULT_MATCHING_CONFIG, MatchingConfig
from app.services.job_matching.engine import (
    CandidateExperienceInput,
    CandidateMatchInput,
    JobMatchInput,
)
from app.services.job_matching.persistence import (
    apply_fields_to_match,
    build_match_fields,
    warm_batch_embeddings,
)
from app.services.profile_extraction import extract_candidate_profile
from app.services.resume_extraction import ResumeExtractionError
from app.services.semantic_matching.embedding_service import EmbeddingService
from app.services.semantic_matching.hybrid import evaluate_hybrid_match
from app.services.semantic_matching.model_manager import EmbeddingBackend
from app.services.semantic_matching.runtime import get_semantic_runtime
from app.services.semantic_matching.semantic_config import (
    DEFAULT_SEMANTIC_CONFIG,
    SemanticConfig,
)

logger = logging.getLogger(__name__)

_SPLIT_LIST_RE = re.compile(r"[,;|/]+")
_DATE_RANGE_FALLBACK_RE = re.compile(
    r"\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z.]*\s+\d{4}|\d{2}/\d{4}|\d{4})"
    r"\s*(?:-|–|—|\bto\b)\s*"
    r"(present|current|now|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z.]*\s+\d{4}|\d{2}/\d{4}|\d{4})\b",
    re.IGNORECASE,
)

SortOption = Literal["score_desc", "score_asc", "date_desc"]


@dataclass(frozen=True)
class MatchRunResult:
    candidate_id: uuid.UUID
    evaluated_count: int
    created_count: int
    updated_count: int
    unchanged_count: int
    failed_count: int
    algorithm_version: str
    scoring_method: str = "deterministic"
    semantic_status: str = "disabled"
    semantic_used_count: int = 0
    semantic_fallback_count: int = 0


def _parse_work_modes(values: list[str]) -> list[WorkMode]:
    found: list[WorkMode] = []
    for raw in values:
        for part in _SPLIT_LIST_RE.split(raw):
            token = part.strip().lower().replace("-", "").replace(" ", "")
            if token == "remote" and WorkMode.REMOTE not in found:
                found.append(WorkMode.REMOTE)
            elif token == "hybrid" and WorkMode.HYBRID not in found:
                found.append(WorkMode.HYBRID)
            elif token in {"onsite", "inoffice", "office"} and WorkMode.ONSITE not in found:
                found.append(WorkMode.ONSITE)
    return found


def _parse_employment_types(values: list[str]) -> list[EmploymentType]:
    mapping = {
        "fulltime": EmploymentType.FULL_TIME,
        "full_time": EmploymentType.FULL_TIME,
        "parttime": EmploymentType.PART_TIME,
        "part_time": EmploymentType.PART_TIME,
        "contract": EmploymentType.CONTRACT,
        "internship": EmploymentType.INTERNSHIP,
        "intern": EmploymentType.INTERNSHIP,
        "freelance": EmploymentType.FREELANCE,
        "temporary": EmploymentType.TEMPORARY,
    }
    found: list[EmploymentType] = []
    for raw in values:
        for part in _SPLIT_LIST_RE.split(raw):
            token = part.strip().lower().replace("-", "").replace(" ", "")
            if token in mapping and mapping[token] not in found:
                found.append(mapping[token])
    return found


def _load_profile_from_resume(
    latest_active: ResumeVersion | None,
) -> CandidateProfileExtraction | None:
    if latest_active is None:
        return None
    if latest_active.structured_data:
        try:
            return CandidateProfileExtraction.model_validate(
                latest_active.structured_data
            )
        except ValidationError:
            logger.warning("Stored structured_data failed validation during matching.")
    if latest_active.raw_text and latest_active.raw_text.strip():
        try:
            return extract_candidate_profile(latest_active.raw_text)
        except ResumeExtractionError:
            return None
    return None


def build_candidate_match_input(candidate: Candidate) -> CandidateMatchInput:
    """Assemble matching evidence from Candidate, active ResumeVersion, and APPROVED memories only."""
    active_resumes = [rv for rv in candidate.resume_versions if rv.is_active]
    latest_active = (
        max(active_resumes, key=lambda rv: rv.version_number)
        if active_resumes
        else None
    )
    profile = _load_profile_from_resume(latest_active)

    skills: list[str] = list(profile.skills) if profile else []
    headline: str | None = candidate.headline or (
        profile.headline.value if profile and profile.headline else None
    )
    summary: str | None = (
        profile.summary.value if profile and profile.summary else None
    )
    location: str | None = candidate.location or (
        profile.location.value if profile and profile.location else None
    )
    experiences: list[CandidateExperienceInput] = (
        [
            CandidateExperienceInput(title=e.title, date_range=e.date_range)
            for e in profile.experience
        ]
        if profile
        else []
    )
    education_texts: list[str] = (
        [e.degree or e.source_text for e in profile.education] if profile else []
    )
    projects: list[str] = (
        [
            " | ".join(p for p in [proj.name, ", ".join(proj.technologies), "; ".join(proj.highlights)] if p)
            or proj.source_text
            for proj in profile.projects
        ]
        if profile
        else []
    )

    desired_roles: list[str] = []
    preferred_locations: list[str] = []
    raw_work_modes: list[str] = []
    raw_emp_types: list[str] = []
    willing_to_relocate: bool | None = None
    explicit_ft_years: float | None = None

    # Only APPROVED memories count as verified facts or preferences.
    for mem in candidate.memories:
        if mem.approval_status is not ApprovalStatus.APPROVED:
            continue
        cat = mem.category
        key = mem.memory_key.lower()
        val = mem.value.strip()
        if not val:
            continue

        if cat == CATEGORY_SKILLS:
            skills.append(val)
        elif cat == CATEGORY_PROJECTS:
            projects.append(val)
        elif cat == CATEGORY_EDUCATION:
            education_texts.append(val)
        elif cat == CATEGORY_EXPERIENCE:
            m = _DATE_RANGE_FALLBACK_RE.search(val)
            title_part = val.split("|", 1)[0].strip() if "|" in val else None
            experiences.append(
                CandidateExperienceInput(
                    title=title_part,
                    date_range=m.group(0) if m else None,
                )
            )
            if key in {"full_time_years", "years_experience"}:
                try:
                    explicit_ft_years = float(val)
                except ValueError:
                    pass
        elif cat == CATEGORY_PROFESSIONAL_DETAILS:
            if key == "headline" and not headline:
                headline = val
            elif key == "summary" and not summary:
                summary = val
        elif cat == CATEGORY_LOCATION_PREFERENCES:
            if key in {"preferred_locations", "preferred_location"}:
                preferred_locations.extend(
                    p.strip() for p in _SPLIT_LIST_RE.split(val) if p.strip()
                )
            elif key == "current_location" and not location:
                location = val
            elif key in {"willing_to_relocate", "relocation"}:
                lowered = val.lower()
                if lowered in {"yes", "true", "willing", "open"}:
                    willing_to_relocate = True
                elif lowered in {"no", "false", "not willing", "unwilling"}:
                    willing_to_relocate = False
        elif cat == CATEGORY_CAREER_PREFERENCES:
            if key in {"desired_roles", "target_roles", "desired_role"}:
                desired_roles.extend(
                    p.strip() for p in _SPLIT_LIST_RE.split(val) if p.strip()
                )
            elif key in {"preferred_work_modes", "work_mode", "work_modes"}:
                raw_work_modes.append(val)
            elif key in {
                "preferred_employment_types",
                "employment_type",
                "employment_types",
            }:
                raw_emp_types.append(val)

    return CandidateMatchInput(
        skills=skills,
        headline=headline,
        summary=summary,
        location=location,
        experience=experiences,
        projects=projects,
        education_texts=education_texts,
        desired_roles=desired_roles,
        preferred_work_modes=_parse_work_modes(raw_work_modes),
        preferred_locations=preferred_locations,
        preferred_employment_types=_parse_employment_types(raw_emp_types),
        willing_to_relocate=willing_to_relocate,
        explicit_full_time_years=explicit_ft_years,
    )


def build_job_match_input(job: Job) -> JobMatchInput:
    """Build pure JobMatchInput from a persisted Job row."""
    return JobMatchInput(
        title=job.title,
        company_name=job.company_name,
        location=job.location,
        work_mode=job.work_mode,
        employment_type=job.employment_type,
        description=job.description,
        required_skills=list(job.required_skills or []),
        experience_min=job.experience_min,
        experience_max=job.experience_max,
    )


def _resolve_semantic_service(
    semantic_config: SemanticConfig,
    embedding_service: EmbeddingService | None,
) -> EmbeddingService | None:
    if not semantic_config.enabled:
        return None
    if embedding_service is not None:
        return embedding_service
    _, service = get_semantic_runtime(semantic_config)
    return service


def _load_candidate_eager(db: Session, candidate_id: uuid.UUID) -> Candidate | None:
    stmt = (
        select(Candidate)
        .where(Candidate.id == candidate_id)
        .options(
            selectinload(Candidate.resume_versions),
            selectinload(Candidate.memories),
        )
    )
    return db.scalar(stmt)


def run_matching_for_candidate(
    db: Session,
    candidate_id: uuid.UUID,
    *,
    max_jobs: int = 50,
    source_name: str | None = None,
    config: MatchingConfig = DEFAULT_MATCHING_CONFIG,
    semantic_config: SemanticConfig = DEFAULT_SEMANTIC_CONFIG,
    embedding_service: EmbeddingService | None = None,
    semantic_backend: EmbeddingBackend | None = None,
) -> MatchRunResult:
    """Calculate or refresh deterministic or hybrid matches for a bounded batch of jobs.

    Avoids N+1 queries, batches semantic embeddings once per run, and skips
    unnecessary DB writes when results and provenance are unchanged.
    """
    candidate = _load_candidate_eager(db, candidate_id)
    if candidate is None:
        raise ValueError("Candidate not found.")

    cand_input = build_candidate_match_input(candidate)

    job_stmt = select(Job).where(Job.status == JobStatus.ACTIVE)
    if source_name is not None:
        job_stmt = job_stmt.where(Job.source_name == source_name.strip().lower())
    job_stmt = job_stmt.order_by(Job.last_seen_at.desc(), Job.id.asc()).limit(max_jobs)
    jobs = list(db.scalars(job_stmt).all())

    if not jobs:
        return MatchRunResult(
            candidate_id=candidate_id,
            evaluated_count=0,
            created_count=0,
            updated_count=0,
            unchanged_count=0,
            failed_count=0,
            algorithm_version=config.algorithm_version,
            scoring_method="deterministic",
            semantic_status="disabled" if not semantic_config.enabled else "available",
        )

    active_sem_service = _resolve_semantic_service(semantic_config, embedding_service)
    if semantic_config.enabled and active_sem_service is not None:
        ok, _err_status, _err_reason = warm_batch_embeddings(
            cand_input,
            jobs,
            build_job_match_input,
            service=active_sem_service,
            config=semantic_config,
            backend=semantic_backend,
        )
        if not ok:
            # Let evaluate_hybrid_match record the exact explicit fallback provenance.
            pass

    job_ids = [j.id for j in jobs]
    existing_by_job_id: dict[uuid.UUID, CandidateJobMatch] = {
        m.job_id: m
        for m in db.scalars(
            select(CandidateJobMatch).where(
                CandidateJobMatch.candidate_id == candidate_id,
                CandidateJobMatch.job_id.in_(job_ids),
            )
        ).all()
    }

    created_count = 0
    updated_count = 0
    unchanged_count = 0
    failed_count = 0
    semantic_used_count = 0
    semantic_fallback_count = 0
    last_semantic_status = "disabled" if not semantic_config.enabled else "available"

    for job in jobs:
        try:
            hybrid_res = evaluate_hybrid_match(
                cand_input,
                build_job_match_input(job),
                matching_config=config,
                semantic_config=semantic_config,
                embedding_service=active_sem_service,
                backend=semantic_backend,
            )
            fields = build_match_fields(hybrid_res, semantic_config)
            last_semantic_status = fields.semantic_status or last_semantic_status
            if fields.scoring_method == "hybrid":
                semantic_used_count += 1
            elif fields.scoring_method == "deterministic_fallback":
                semantic_fallback_count += 1

            existing = existing_by_job_id.get(job.id)
            if existing is not None:
                if apply_fields_to_match(existing, fields):
                    updated_count += 1
                else:
                    unchanged_count += 1
            else:
                new_match = CandidateJobMatch(
                    candidate_id=candidate_id,
                    job_id=job.id,
                    overall_score=fields.overall_score,
                    deterministic_score=fields.deterministic_score,
                    semantic_score=fields.semantic_score,
                    match_category=fields.match_category,
                    completeness_score=fields.completeness_score,
                    dimension_scores=fields.dimension_scores,
                    explanation=fields.explanation,
                    algorithm_version=fields.algorithm_version,
                    scoring_method=fields.scoring_method,
                    hybrid_version=fields.hybrid_version,
                    semantic_enabled=fields.semantic_enabled,
                    semantic_status=fields.semantic_status,
                    semantic_model_name=fields.semantic_model_name,
                    semantic_model_version=fields.semantic_model_version,
                    semantic_fallback_reason=fields.semantic_fallback_reason,
                )
                try:
                    with db.begin_nested():
                        db.add(new_match)
                        db.flush()
                    created_count += 1
                    existing_by_job_id[job.id] = new_match
                except IntegrityError:
                    unchanged_count += 1
        except SQLAlchemyError as exc:
            failed_count += 1
            logger.error("Match persistence error: %s", type(exc).__name__)

    try:
        if created_count > 0 or updated_count > 0:
            db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Match batch commit failed: %s", type(exc).__name__)
        raise

    if semantic_used_count > 0:
        run_method = "hybrid"
    elif semantic_fallback_count > 0:
        run_method = "deterministic_fallback"
    else:
        run_method = "deterministic"

    return MatchRunResult(
        candidate_id=candidate_id,
        evaluated_count=len(jobs),
        created_count=created_count,
        updated_count=updated_count,
        unchanged_count=unchanged_count,
        failed_count=failed_count,
        algorithm_version=config.algorithm_version,
        scoring_method=run_method,
        semantic_status=last_semantic_status,
        semantic_used_count=semantic_used_count,
        semantic_fallback_count=semantic_fallback_count,
    )


def get_or_compute_job_match(
    db: Session,
    candidate_id: uuid.UUID,
    job_id: uuid.UUID,
    *,
    config: MatchingConfig = DEFAULT_MATCHING_CONFIG,
    semantic_config: SemanticConfig = DEFAULT_SEMANTIC_CONFIG,
    embedding_service: EmbeddingService | None = None,
    semantic_backend: EmbeddingBackend | None = None,
    force_recompute: bool = False,
) -> CandidateJobMatch | None:
    """Return existing persisted match for (candidate_id, job_id) or compute it."""
    job = db.get(Job, job_id)
    if job is None:
        return None

    existing = db.scalar(
        select(CandidateJobMatch)
        .options(joinedload(CandidateJobMatch.job))
        .where(
            CandidateJobMatch.candidate_id == candidate_id,
            CandidateJobMatch.job_id == job_id,
        )
    )
    if existing is not None and not force_recompute:
        # Refresh existing row if caller explicitly enabled semantic matching for it.
        if not (semantic_config.enabled and not existing.semantic_enabled):
            return existing

    candidate = _load_candidate_eager(db, candidate_id)
    if candidate is None:
        return None

    active_sem_service = _resolve_semantic_service(semantic_config, embedding_service)
    hybrid_res = evaluate_hybrid_match(
        build_candidate_match_input(candidate),
        build_job_match_input(job),
        matching_config=config,
        semantic_config=semantic_config,
        embedding_service=active_sem_service,
        backend=semantic_backend,
    )
    fields = build_match_fields(hybrid_res, semantic_config)

    if existing is not None:
        if apply_fields_to_match(existing, fields):
            db.commit()
        return existing

    new_match = CandidateJobMatch(
        candidate_id=candidate_id,
        job_id=job.id,
        overall_score=fields.overall_score,
        deterministic_score=fields.deterministic_score,
        semantic_score=fields.semantic_score,
        match_category=fields.match_category,
        completeness_score=fields.completeness_score,
        dimension_scores=fields.dimension_scores,
        explanation=fields.explanation,
        algorithm_version=fields.algorithm_version,
        scoring_method=fields.scoring_method,
        hybrid_version=fields.hybrid_version,
        semantic_enabled=fields.semantic_enabled,
        semantic_status=fields.semantic_status,
        semantic_model_name=fields.semantic_model_name,
        semantic_model_version=fields.semantic_model_version,
        semantic_fallback_reason=fields.semantic_fallback_reason,
    )
    try:
        db.add(new_match)
        db.commit()
    except IntegrityError:
        db.rollback()
        return db.scalar(
            select(CandidateJobMatch)
            .options(joinedload(CandidateJobMatch.job))
            .where(
                CandidateJobMatch.candidate_id == candidate_id,
                CandidateJobMatch.job_id == job_id,
            )
        )

    return db.scalar(
        select(CandidateJobMatch)
        .options(joinedload(CandidateJobMatch.job))
        .where(CandidateJobMatch.id == new_match.id)
    )


def list_candidate_matches(
    db: Session,
    candidate_id: uuid.UUID,
    *,
    min_score: Decimal | None = None,
    category: MatchCategory | None = None,
    sort_by: SortOption = "score_desc",
    limit: int = 50,
    offset: int = 0,
) -> list[CandidateJobMatch]:
    """List paginated candidate matches with eager-loaded Job summaries."""
    stmt = (
        select(CandidateJobMatch)
        .options(joinedload(CandidateJobMatch.job))
        .where(CandidateJobMatch.candidate_id == candidate_id)
    )
    if min_score is not None:
        stmt = stmt.where(
            CandidateJobMatch.overall_score.is_not(None),
            CandidateJobMatch.overall_score >= min_score,
        )
    if category is not None:
        stmt = stmt.where(CandidateJobMatch.match_category == category)

    if sort_by == "score_asc":
        stmt = stmt.order_by(
            CandidateJobMatch.overall_score.asc().nulls_last(),
            CandidateJobMatch.id.asc(),
        )
    elif sort_by == "date_desc":
        stmt = stmt.order_by(
            CandidateJobMatch.updated_at.desc(),
            CandidateJobMatch.id.asc(),
        )
    else:
        stmt = stmt.order_by(
            CandidateJobMatch.overall_score.desc().nulls_last(),
            CandidateJobMatch.id.asc(),
        )

    stmt = stmt.limit(limit).offset(offset)
    return list(db.scalars(stmt).all())
