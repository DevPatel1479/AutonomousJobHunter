import uuid
from dataclasses import replace
from decimal import Decimal
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.rate_limit import resume_processing_rate_limit
from app.db.session import get_db
from app.models import Candidate, CandidateJobMatch, MatchCategory, User
from app.schemas.match import (
    CandidateJobMatchResponse,
    DimensionEvaluation,
    JobSummary,
    MatchExplanation,
    MatchRunRequest,
    MatchRunSummaryResponse,
)
from app.services.job_matching.service import (
    get_or_compute_job_match,
    list_candidate_matches,
    run_matching_for_candidate,
)
from app.services.semantic_matching.runtime import get_semantic_runtime
from app.services.semantic_matching.schemas import SemanticStatusResponse
from app.services.semantic_matching.semantic_config import SemanticConfig

router = APIRouter(tags=["Job Matching"])


def _get_user_candidate_id(db: Session, current_user: User) -> uuid.UUID:
    candidate_id = db.scalar(
        select(Candidate.id).where(Candidate.user_id == current_user.id)
    )
    if candidate_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Candidate profile not found for this account.",
        )
    return candidate_id


def _effective_semantic_config(
    settings: Settings,
    use_semantic: bool | None,
) -> SemanticConfig:
    cfg = SemanticConfig.from_settings(settings)
    if use_semantic is None:
        return cfg
    return replace(cfg, enabled=use_semantic)


def _serialize_match(match: CandidateJobMatch) -> CandidateJobMatchResponse:
    return CandidateJobMatchResponse(
        id=match.id,
        candidate_id=match.candidate_id,
        job_id=match.job_id,
        overall_score=match.overall_score,
        deterministic_score=match.deterministic_score,
        semantic_score=match.semantic_score,
        match_category=match.match_category,
        completeness_score=match.completeness_score,
        algorithm_version=match.algorithm_version,
        scoring_method=match.scoring_method,  # type: ignore[arg-type]
        hybrid_version=match.hybrid_version,
        semantic_enabled=match.semantic_enabled,
        semantic_status=match.semantic_status,
        semantic_model_name=match.semantic_model_name,
        semantic_model_version=match.semantic_model_version,
        semantic_fallback_reason=match.semantic_fallback_reason,
        dimension_scores={
            k: DimensionEvaluation.model_validate(v)
            for k, v in match.dimension_scores.items()
        },
        explanation=MatchExplanation.model_validate(match.explanation),
        job=JobSummary.model_validate(match.job),
        created_at=match.created_at,
        updated_at=match.updated_at,
    )


@router.post(
    "/matches/run",
    response_model=MatchRunSummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="Calculate or refresh job matches for the authenticated user's candidate",
    dependencies=[Depends(resume_processing_rate_limit)],
)
def run_my_matches(
    payload: MatchRunRequest,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> MatchRunSummaryResponse:
    """Run bounded deterministic or hybrid matching strictly for the authenticated user."""
    candidate_id = _get_user_candidate_id(db, current_user)
    sem_cfg = _effective_semantic_config(settings, payload.use_semantic)
    result = run_matching_for_candidate(
        db,
        candidate_id,
        max_jobs=payload.max_jobs,
        source_name=payload.source_name,
        semantic_config=sem_cfg,
    )
    return MatchRunSummaryResponse(
        candidate_id=result.candidate_id,
        evaluated_count=result.evaluated_count,
        created_count=result.created_count,
        updated_count=result.updated_count,
        unchanged_count=result.unchanged_count,
        failed_count=result.failed_count,
        algorithm_version=result.algorithm_version,
        scoring_method=result.scoring_method,  # type: ignore[arg-type]
        semantic_status=result.semantic_status,
        semantic_used_count=result.semantic_used_count,
        semantic_fallback_count=result.semantic_fallback_count,
    )


@router.get(
    "/matches",
    response_model=list[CandidateJobMatchResponse],
    status_code=status.HTTP_200_OK,
    summary="List paginated job matches for the authenticated user's candidate",
)
def get_my_matches(
    min_score: Decimal | None = Query(default=None, ge=0, le=100),
    category: MatchCategory | None = Query(default=None),
    sort_by: Literal["score_desc", "score_asc", "date_desc"] = Query(
        default="score_desc"
    ),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[CandidateJobMatchResponse]:
    """Return filtered, sorted, paginated matches for the authenticated user."""
    candidate_id = _get_user_candidate_id(db, current_user)
    matches = list_candidate_matches(
        db,
        candidate_id,
        min_score=min_score,
        category=category,
        sort_by=sort_by,
        limit=limit,
        offset=offset,
    )
    return [_serialize_match(m) for m in matches]


@router.get(
    "/matches/semantic-status",
    response_model=SemanticStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Check local semantic embedding model status without downloading",
)
def get_semantic_status(
    _current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> SemanticStatusResponse:
    """Return explicit local semantic availability without triggering network downloads."""
    cfg = SemanticConfig.from_settings(settings)
    manager, _ = get_semantic_runtime(cfg)
    if not cfg.enabled:
        status_code, detail = ("disabled", "Semantic matching is disabled via configuration.")
    elif manager.is_loaded:
        status_code, detail = ("available", f"Model '{cfg.model_name}' is loaded and ready.")
    else:
        status_code, detail = manager.check_availability()
    return SemanticStatusResponse(
        enabled=cfg.enabled,
        status=status_code,  # type: ignore[arg-type]
        model_name=cfg.model_name,
        device=cfg.device,
        loaded=manager.is_loaded,
        local_files_only=cfg.local_files_only,
        detail=detail,
    )


@router.get(
    "/matches/{match_id}",
    response_model=CandidateJobMatchResponse,
    status_code=status.HTTP_200_OK,
    summary="Get detailed match information by ID",
)
def get_match_detail(
    match_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CandidateJobMatchResponse:
    """Return a single match record enforcing authenticated ownership."""
    row = db.execute(
        select(CandidateJobMatch, Candidate.user_id)
        .join(Candidate, CandidateJobMatch.candidate_id == Candidate.id)
        .options(joinedload(CandidateJobMatch.job))
        .where(CandidateJobMatch.id == match_id)
    ).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job match not found.",
        )
    match, owner_user_id = row
    if owner_user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied.",
        )
    return _serialize_match(match)


@router.get(
    "/{job_id}/match",
    response_model=CandidateJobMatchResponse,
    status_code=status.HTTP_200_OK,
    summary="Get or compute the authenticated candidate's match against one job",
)
def get_job_match(
    job_id: uuid.UUID,
    use_semantic: bool | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> CandidateJobMatchResponse:
    """Return existing match or compute and persist it for the authenticated candidate."""
    candidate_id = _get_user_candidate_id(db, current_user)
    sem_cfg = _effective_semantic_config(settings, use_semantic)
    match = get_or_compute_job_match(
        db,
        candidate_id,
        job_id,
        semantic_config=sem_cfg,
    )
    if match is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found.",
        )
    return _serialize_match(match)
