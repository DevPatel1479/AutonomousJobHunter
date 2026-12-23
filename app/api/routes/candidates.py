import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_current_user,
    require_owned_candidate,
    require_owned_memory,
)
from app.core.config import Settings, get_settings
from app.core.rate_limit import resume_processing_rate_limit
from app.db.session import get_db
from app.models import Candidate, DiscoveryTriggerMode, ResumeVersion, User
from app.schemas.answer import ApplicationAnswerResponse
from app.schemas.candidate import (
    CandidateCreateRequest,
    CandidateInfoResponse,
    CandidateIntelligenceProfileResponse,
    ProfileProcessingStatus,
    ResumeMetadataSummary,
    ResumePipelineResultResponse,
)
from app.schemas.memory import (
    CandidateMemoryResponse,
    MemoryConflictGroupResponse,
)
from app.services.application_answers import AnswerView
from app.services.auth import AuthError, create_candidate_for_user
from app.services.candidate_intelligence import (
    get_consolidated_candidate_profile,
    process_candidate_resume_pipeline,
)
from app.services.candidate_memory import (
    CandidateMemoryError,
    MemoryConflictGroup,
    approve_memory,
    reject_memory,
)
from app.services.job_discovery.discovery_orchestrator import enqueue_discovery_task
from app.services.malware_scan import MalwareScanError
from app.services.resume_extraction import ResumeExtractionError
from app.services.resume_upload import ResumeUploadError

router = APIRouter(tags=["Candidates"])


def _serialize_resume_summary(rv: ResumeVersion) -> ResumeMetadataSummary:
    return ResumeMetadataSummary(
        id=rv.id,
        version_number=rv.version_number,
        label=rv.label,
        original_filename=rv.original_filename,
        mime_type=rv.mime_type,
        file_hash=rv.file_hash,
        is_active=rv.is_active,
        has_extracted_text=bool(rv.raw_text and rv.raw_text.strip()),
        has_structured_profile=bool(rv.structured_data),
        created_at=rv.created_at,
        updated_at=rv.updated_at,
    )


def _serialize_conflict(group: MemoryConflictGroup) -> MemoryConflictGroupResponse:
    return MemoryConflictGroupResponse(
        category=group.category,
        memory_key=group.memory_key,
        highest_authority_memory_id=group.highest_authority_memory_id,
        authority_note=group.authority_note,
        memories=[CandidateMemoryResponse.model_validate(m) for m in group.memories],
    )


def _serialize_answer_view(view: AnswerView) -> ApplicationAnswerResponse:
    rec = view.record
    return ApplicationAnswerResponse(
        id=rec.id,
        candidate_id=rec.candidate_id,
        question=rec.question,
        normalized_question_key=view.normalized_question_key,
        answer=rec.answer,
        category=view.category,
        is_job_specific=view.is_job_specific,
        job_context=view.job_context,
        is_sensitive=view.is_sensitive,
        requires_explicit_confirmation=view.is_sensitive,
        approval_status=rec.approval_status,
        superseded_answer_id=view.superseded_answer_id,
        created_at=rec.created_at,
        updated_at=rec.updated_at,
    )


def _build_profile_response(
    db: Session,
    candidate_id: uuid.UUID,
) -> CandidateIntelligenceProfileResponse:
    agg = get_consolidated_candidate_profile(db=db, candidate_id=candidate_id)

    resume_summary = (
        _serialize_resume_summary(agg.latest_active_resume)
        if agg.latest_active_resume is not None
        else None
    )

    processing_status = ProfileProcessingStatus(
        has_resume=resume_summary is not None,
        has_extracted_text=bool(resume_summary and resume_summary.has_extracted_text),
        has_structured_profile=agg.extracted_profile is not None,
        has_approved_memories=bool(agg.approved_memories),
        has_pending_memories=bool(agg.pending_memories),
        has_rejected_memories=bool(agg.rejected_memories),
        has_unresolved_conflicts=bool(agg.unresolved_conflicts),
        has_reusable_answers=bool(agg.reusable_approved_answers),
        incomplete_steps=agg.incomplete_steps,
    )

    return CandidateIntelligenceProfileResponse(
        candidate=CandidateInfoResponse.model_validate(agg.candidate),
        resume_version_count=agg.resume_version_count,
        latest_active_resume=resume_summary,
        extracted_profile_source=agg.extracted_profile_source,
        extracted_from_resume_version_id=agg.extracted_from_resume_version_id,
        extracted_profile=agg.extracted_profile,
        approved_memories=[
            CandidateMemoryResponse.model_validate(m) for m in agg.approved_memories
        ],
        pending_memories=[
            CandidateMemoryResponse.model_validate(m) for m in agg.pending_memories
        ],
        rejected_memories=[
            CandidateMemoryResponse.model_validate(m) for m in agg.rejected_memories
        ],
        unresolved_conflicts=[
            _serialize_conflict(group) for group in agg.unresolved_conflicts
        ],
        reusable_approved_answers=[
            _serialize_answer_view(v) for v in agg.reusable_approved_answers
        ],
        processing_status=processing_status,
    )


@router.post(
    "",
    response_model=CandidateInfoResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create the authenticated user's candidate profile",
)
def create_candidate(
    payload: CandidateCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CandidateInfoResponse:
    """Create the single candidate profile bound to the authenticated user."""
    try:
        candidate = create_candidate_for_user(
            db,
            user=current_user,
            full_name=payload.full_name,
            email=payload.email,
            phone=payload.phone,
            location=payload.location,
            headline=payload.headline,
            linkedin_url=payload.linkedin_url,
            github_url=payload.github_url,
            portfolio_url=payload.portfolio_url,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return CandidateInfoResponse.model_validate(candidate)


@router.get(
    "/me",
    response_model=CandidateIntelligenceProfileResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve the authenticated user's own consolidated candidate profile",
)
def get_my_candidate_profile(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CandidateIntelligenceProfileResponse:
    """Return the consolidated profile owned by the authenticated user."""
    candidate_id = db.scalar(
        select(Candidate.id).where(Candidate.user_id == current_user.id)
    )
    if candidate_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Candidate profile not found for this account.",
        )
    return _build_profile_response(db=db, candidate_id=candidate_id)


@router.get(
    "/{candidate_id}/profile",
    response_model=CandidateIntelligenceProfileResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve consolidated candidate intelligence profile",
)
def get_candidate_profile(
    candidate_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CandidateIntelligenceProfileResponse:
    """Return consolidated profile after verifying authenticated ownership."""
    require_owned_candidate(db, candidate_id, current_user)
    try:
        return _build_profile_response(db=db, candidate_id=candidate_id)
    except ResumeUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post(
    "/{candidate_id}/resumes/process",
    response_model=ResumePipelineResultResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload, extract text, extract profile, and propose pending memories",
    dependencies=[Depends(resume_processing_rate_limit)],
)
async def process_candidate_resume(
    candidate_id: uuid.UUID,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ResumePipelineResultResponse:
    """Run the atomic Candidate Intelligence ingestion pipeline for one upload."""
    require_owned_candidate(db, candidate_id, current_user)
    try:
        outcome = await process_candidate_resume_pipeline(
            db=db,
            settings=settings,
            candidate_id=candidate_id,
            upload=file,
        )
    except (ResumeUploadError, ResumeExtractionError, MalwareScanError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    # Enqueue immediate discovery task AFTER resume transaction committed (never blocks upload).
    if settings.discovery_immediate_enabled:
        try:
            enqueue_discovery_task(
                db=db,
                candidate_id=candidate_id,
                trigger_mode=DiscoveryTriggerMode.IMMEDIATE,
                resume_version_id=outcome.resume_version.id,
                schedule_interval_hours=settings.discovery_schedule_interval_hours,
                max_queries=settings.discovery_max_queries_per_run,
            )
        except Exception:
            db.rollback()

    return ResumePipelineResultResponse(
        candidate_id=outcome.candidate_id,
        resume=_serialize_resume_summary(outcome.resume_version),
        previous_active_resume_id=outcome.previous_active_resume_id,
        change_classification=outcome.change_classification,
        text_extraction_status=outcome.text_extraction_status,
        profile_extraction_status=outcome.profile_extraction_status,
        memory_proposal_status=outcome.memory_proposal_status,
        extracted_profile=outcome.extracted_profile,
        created_memory_count=len(outcome.created_memories),
        skipped_duplicate_memory_count=outcome.skipped_duplicate_memory_count,
        conflict_count=len(outcome.conflicts),
        created_memories=[
            CandidateMemoryResponse.model_validate(m) for m in outcome.created_memories
        ],
        conflicts=[_serialize_conflict(group) for group in outcome.conflicts],
        warnings=outcome.warnings,
    )


@router.post(
    "/{candidate_id}/memories/{memory_id}/approve",
    response_model=CandidateMemoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Approve a pending memory owned by the specified candidate",
)
def approve_candidate_owned_memory(
    candidate_id: uuid.UUID,
    memory_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CandidateMemoryResponse:
    """Candidate-scoped approval route enforcing authenticated ownership."""
    require_owned_candidate(db, candidate_id, current_user)
    require_owned_memory(
        db,
        memory_id,
        current_user,
        expected_candidate_id=candidate_id,
    )
    try:
        memory = approve_memory(db=db, memory_id=memory_id, candidate_id=candidate_id)
    except CandidateMemoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return CandidateMemoryResponse.model_validate(memory)


@router.post(
    "/{candidate_id}/memories/{memory_id}/reject",
    response_model=CandidateMemoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Reject a pending memory owned by the specified candidate",
)
def reject_candidate_owned_memory(
    candidate_id: uuid.UUID,
    memory_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CandidateMemoryResponse:
    """Candidate-scoped rejection route enforcing authenticated ownership."""
    require_owned_candidate(db, candidate_id, current_user)
    require_owned_memory(
        db,
        memory_id,
        current_user,
        expected_candidate_id=candidate_id,
    )
    try:
        memory = reject_memory(db=db, memory_id=memory_id, candidate_id=candidate_id)
    except CandidateMemoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return CandidateMemoryResponse.model_validate(memory)
