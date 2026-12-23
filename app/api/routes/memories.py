import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_current_user,
    require_owned_candidate,
    require_owned_memory,
    require_owned_resume_version,
)
from app.core.rate_limit import resume_processing_rate_limit
from app.db.session import get_db
from app.models import User
from app.models.enums import ApprovalStatus
from app.schemas.memory import (
    CandidateMemoryResponse,
    MemoryConflictGroupResponse,
    MemoryProposalResponse,
)
from app.services.candidate_memory import (
    CandidateMemoryError,
    MemoryConflictGroup,
    approve_memory,
    detect_memory_conflicts,
    list_candidate_memories,
    propose_memories_from_resume,
    reject_memory,
)

router = APIRouter(tags=["Candidate Memories"])


def _serialize_conflict(group: MemoryConflictGroup) -> MemoryConflictGroupResponse:
    return MemoryConflictGroupResponse(
        category=group.category,
        memory_key=group.memory_key,
        highest_authority_memory_id=group.highest_authority_memory_id,
        authority_note=group.authority_note,
        memories=[CandidateMemoryResponse.model_validate(m) for m in group.memories],
    )


@router.post(
    "/propose/{resume_version_id}",
    response_model=MemoryProposalResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate pending candidate memory proposals from a resume version",
    dependencies=[Depends(resume_processing_rate_limit)],
)
def propose_memories(
    resume_version_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MemoryProposalResponse:
    """Extract deterministic facts from an owned resume's raw_text and store pending proposals."""
    require_owned_resume_version(db, resume_version_id, current_user)
    try:
        result = propose_memories_from_resume(db=db, resume_version_id=resume_version_id)
    except CandidateMemoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return MemoryProposalResponse(
        candidate_id=result.candidate_id,
        resume_version_id=result.resume_version_id,
        version_number=result.version_number,
        created_count=len(result.created_memories),
        skipped_duplicate_count=result.skipped_duplicate_count,
        conflict_count=len(result.conflicts),
        created_memories=[
            CandidateMemoryResponse.model_validate(m) for m in result.created_memories
        ],
        conflicts=[_serialize_conflict(group) for group in result.conflicts],
    )


@router.get(
    "/candidates/{candidate_id}",
    response_model=list[CandidateMemoryResponse],
    status_code=status.HTTP_200_OK,
    summary="List candidate memories",
)
def get_candidate_memories(
    candidate_id: uuid.UUID,
    category: str | None = Query(default=None),
    approval_status: ApprovalStatus | None = Query(default=None),
    resume_version_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[CandidateMemoryResponse]:
    """Return memories for an owned candidate with optional filters and pagination."""
    require_owned_candidate(db, candidate_id, current_user)
    try:
        memories = list_candidate_memories(
            db=db,
            candidate_id=candidate_id,
            category=category,
            approval_status=approval_status,
            resume_version_id=resume_version_id,
            limit=limit,
            offset=offset,
        )
    except CandidateMemoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return [CandidateMemoryResponse.model_validate(m) for m in memories]


@router.get(
    "/candidates/{candidate_id}/conflicts",
    response_model=list[MemoryConflictGroupResponse],
    status_code=status.HTTP_200_OK,
    summary="Detect unresolved candidate memory conflicts",
)
def get_candidate_memory_conflicts(
    candidate_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[MemoryConflictGroupResponse]:
    """List memory keys with multiple distinct non-rejected values for an owned candidate."""
    require_owned_candidate(db, candidate_id, current_user)
    try:
        conflicts = detect_memory_conflicts(db=db, candidate_id=candidate_id)
    except CandidateMemoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return [_serialize_conflict(group) for group in conflicts]


@router.post(
    "/{memory_id}/approve",
    response_model=CandidateMemoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Approve a pending candidate memory",
)
def approve_candidate_memory(
    memory_id: uuid.UUID,
    candidate_id: uuid.UUID | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CandidateMemoryResponse:
    """Transition an owned pending memory to approved without modifying other records."""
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
    "/{memory_id}/reject",
    response_model=CandidateMemoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Reject a pending candidate memory",
)
def reject_candidate_memory(
    memory_id: uuid.UUID,
    candidate_id: uuid.UUID | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CandidateMemoryResponse:
    """Transition an owned pending memory to rejected while preserving its history."""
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
