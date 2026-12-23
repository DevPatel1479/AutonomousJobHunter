from __future__ import annotations

import uuid
from datetime import datetime, timezone
from decimal import Decimal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.rate_limit import resume_processing_rate_limit
from app.db.session import get_db, get_session_factory
from app.models import (
    ApprovalStatus,
    Candidate,
    CandidateDiscoveryTask,
    CandidateMemory,
    DiscoveryTaskStatus,
    DiscoveryTriggerMode,
    MatchCategory,
    MemorySource,
    User,
)
from app.schemas.discovery import (
    DiscoveryPreferencesRequest,
    DiscoveryPreferencesResponse,
    DiscoveryStartRequest,
    DiscoveryStatusResponse,
    DiscoveryTaskResponse,
    RecommendedJobResponse,
    SearchPlanQueryResponse,
    SearchPlanResponse,
)
from app.services.candidate_memory import (
    CATEGORY_CAREER_PREFERENCES,
    CATEGORY_LOCATION_PREFERENCES,
)
from app.services.job_discovery.discovery_orchestrator import (
    enqueue_discovery_task,
    execute_discovery_task,
    plan_candidate_discovery,
)
from app.services.job_matching.service import list_candidate_matches
from app.api.routes.matches import _serialize_match

router = APIRouter(tags=["Autonomous Discovery"])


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


def _build_plan_response(db: Session, candidate_id: uuid.UUID, max_queries: int) -> SearchPlanResponse:
    plan = plan_candidate_discovery(db, candidate_id, max_queries=max_queries)
    return SearchPlanResponse(
        candidate_id=candidate_id,
        experience_level=plan.experience_level,
        professional_skills=plan.skill_classification.professional_skills,
        internship_or_freelance_skills=plan.skill_classification.internship_or_freelance_skills,
        project_skills=plan.skill_classification.project_skills,
        unverified_skills=plan.skill_classification.unverified_skills,
        queries=[
            SearchPlanQueryResponse(
                query_text=q.query_text,
                keywords=q.keywords,
                role_title=q.role_title,
                location=q.location,
                work_mode=q.work_mode,
                rationale=q.rationale,
                priority=q.priority,
            )
            for q in plan.queries
        ],
        assumptions=plan.assumptions,
    )


async def _run_task_in_background(task_id: uuid.UUID, settings: Settings, use_semantic: bool | None) -> None:
    session_factory = get_session_factory()
    with session_factory() as bg_db:
        try:
            await execute_discovery_task(bg_db, task_id, settings=settings, use_semantic=use_semantic)
        except Exception:
            bg_db.rollback()


def _upsert_approved_memory(
    db: Session,
    candidate_id: uuid.UUID,
    category: str,
    memory_key: str,
    value: str,
) -> None:
    existing = db.scalar(
        select(CandidateMemory).where(
            CandidateMemory.candidate_id == candidate_id,
            CandidateMemory.category == category,
            CandidateMemory.memory_key == memory_key,
            CandidateMemory.approval_status == ApprovalStatus.APPROVED,
        )
    )
    if existing is not None:
        existing.value = value
        existing.source_type = MemorySource.USER_INPUT
        existing.confidence = 1.0
    else:
        db.add(
            CandidateMemory(
                candidate_id=candidate_id,
                category=category,
                memory_key=memory_key,
                value=value,
                source_type=MemorySource.USER_INPUT,
                source_reference="discovery_preferences",
                confidence=1.0,
                approval_status=ApprovalStatus.APPROVED,
            )
        )


@router.get(
    "/discovery/queries",
    response_model=SearchPlanResponse,
    status_code=status.HTTP_200_OK,
    summary="Preview the resume-driven search queries and assumptions for the authenticated candidate",
)
def get_my_discovery_queries(
    max_queries: int = Query(default=6, ge=1, le=15),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SearchPlanResponse:
    candidate_id = _get_user_candidate_id(db, current_user)
    return _build_plan_response(db, candidate_id, max_queries)


@router.post(
    "/discovery/start",
    response_model=DiscoveryTaskResponse,
    status_code=status.HTTP_200_OK,
    summary="Start a bounded resume-driven manual discovery run for the authenticated candidate",
    dependencies=[Depends(resume_processing_rate_limit)],
)
async def start_my_discovery(
    payload: DiscoveryStartRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> DiscoveryTaskResponse:
    candidate_id = _get_user_candidate_id(db, current_user)
    max_q = payload.max_queries or settings.discovery_max_queries_per_run
    task, created = enqueue_discovery_task(
        db,
        candidate_id,
        trigger_mode=DiscoveryTriggerMode.MANUAL,
        schedule_interval_hours=settings.discovery_schedule_interval_hours,
        max_queries=max_q,
    )
    if created:
        if payload.run_immediately:
            task = await execute_discovery_task(
                db,
                task.id,
                settings=settings,
                use_semantic=payload.use_semantic,
            )
        else:
            background_tasks.add_task(_run_task_in_background, task.id, settings, payload.use_semantic)
    return DiscoveryTaskResponse.model_validate(task)


@router.get(
    "/discovery/status",
    response_model=DiscoveryStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve current discovery status and schedule for the authenticated candidate",
)
def get_my_discovery_status(
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> DiscoveryStatusResponse:
    candidate_id = _get_user_candidate_id(db, current_user)
    latest = db.scalar(
        select(CandidateDiscoveryTask)
        .where(CandidateDiscoveryTask.candidate_id == candidate_id)
        .order_by(CandidateDiscoveryTask.created_at.desc(), CandidateDiscoveryTask.id.asc())
        .limit(1)
    )
    has_active = bool(
        latest is not None
        and latest.status in {DiscoveryTaskStatus.QUEUED, DiscoveryTaskStatus.RUNNING}
    )
    return DiscoveryStatusResponse(
        candidate_id=candidate_id,
        has_active_task=has_active,
        latest_task=DiscoveryTaskResponse.model_validate(latest) if latest is not None else None,
        next_scheduled_at=latest.next_scheduled_at if latest is not None else None,
        scheduler_enabled=settings.discovery_scheduler_enabled,
        schedule_interval_hours=settings.discovery_schedule_interval_hours,
    )


@router.get(
    "/discovery/tasks",
    response_model=list[DiscoveryTaskResponse],
    status_code=status.HTTP_200_OK,
    summary="List candidate-scoped discovery task history",
)
def list_my_discovery_tasks(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DiscoveryTaskResponse]:
    candidate_id = _get_user_candidate_id(db, current_user)
    rows = db.scalars(
        select(CandidateDiscoveryTask)
        .where(CandidateDiscoveryTask.candidate_id == candidate_id)
        .order_by(CandidateDiscoveryTask.created_at.desc(), CandidateDiscoveryTask.id.asc())
        .limit(limit)
        .offset(offset)
    ).all()
    return [DiscoveryTaskResponse.model_validate(r) for r in rows]


@router.post(
    "/discovery/preferences",
    response_model=DiscoveryPreferencesResponse,
    status_code=status.HTTP_200_OK,
    summary="Save explicit candidate search preferences as approved CandidateMemory entries",
)
def update_my_discovery_preferences(
    payload: DiscoveryPreferencesRequest,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> DiscoveryPreferencesResponse:
    candidate_id = _get_user_candidate_id(db, current_user)
    saved: list[str] = []

    if payload.desired_roles is not None:
        cleaned = ", ".join(r.strip() for r in payload.desired_roles if r.strip())
        if cleaned:
            _upsert_approved_memory(db, candidate_id, CATEGORY_CAREER_PREFERENCES, "desired_roles", cleaned)
            saved.append("desired_roles")
    if payload.preferred_locations is not None:
        cleaned = ", ".join(loc.strip() for loc in payload.preferred_locations if loc.strip())
        if cleaned:
            _upsert_approved_memory(db, candidate_id, CATEGORY_LOCATION_PREFERENCES, "preferred_locations", cleaned)
            saved.append("preferred_locations")
    if payload.preferred_work_modes is not None and payload.preferred_work_modes:
        cleaned = ", ".join(m.value for m in payload.preferred_work_modes)
        _upsert_approved_memory(db, candidate_id, CATEGORY_CAREER_PREFERENCES, "preferred_work_modes", cleaned)
        saved.append("preferred_work_modes")
    if payload.preferred_employment_types is not None and payload.preferred_employment_types:
        cleaned = ", ".join(t.value for t in payload.preferred_employment_types)
        _upsert_approved_memory(db, candidate_id, CATEGORY_CAREER_PREFERENCES, "preferred_employment_types", cleaned)
        saved.append("preferred_employment_types")
    if payload.willing_to_relocate is not None:
        _upsert_approved_memory(
            db,
            candidate_id,
            CATEGORY_LOCATION_PREFERENCES,
            "willing_to_relocate",
            "yes" if payload.willing_to_relocate else "no",
        )
        saved.append("willing_to_relocate")

    if saved:
        db.commit()

    return DiscoveryPreferencesResponse(
        candidate_id=candidate_id,
        saved_keys=saved,
        search_plan=_build_plan_response(db, candidate_id, settings.discovery_max_queries_per_run),
    )


@router.get(
    "/recommended",
    response_model=list[RecommendedJobResponse],
    status_code=status.HTTP_200_OK,
    summary="Return personalized recommended jobs with hybrid match provenance and freshness",
)
def get_recommended_jobs(
    min_score: Decimal | None = Query(default=None, ge=0, le=100),
    category: MatchCategory | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[RecommendedJobResponse]:
    candidate_id = _get_user_candidate_id(db, current_user)
    matches = list_candidate_matches(
        db,
        candidate_id,
        min_score=min_score,
        category=category,
        sort_by="score_desc",
        limit=limit,
        offset=offset,
    )
    now = datetime.now(timezone.utc)
    feed: list[RecommendedJobResponse] = []
    for m in matches:
        pub = m.job.published_at
        freshness: float | None = None
        if pub is not None:
            pub_utc = pub if pub.tzinfo is not None else pub.replace(tzinfo=timezone.utc)
            freshness = round(max(0.0, (now - pub_utc).total_seconds() / 3600.0), 1)
        note = (
            "Discovered via permitted public ATS/API source."
            if m.job.source_name in {"greenhouse", "lever", "jobicy"}
            else "Extracted from public web page; verify details on employer site."
        )
        feed.append(
            RecommendedJobResponse(
                match=_serialize_match(m),
                freshness_hours=freshness,
                original_application_url=m.job.original_url,
                verification_note=note,
            )
        )
    return feed
