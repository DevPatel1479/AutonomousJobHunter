import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_current_user,
    require_owned_answer,
    require_owned_candidate,
)
from app.db.session import get_db
from app.models import User
from app.models.enums import ApprovalStatus
from app.schemas.answer import (
    AnswerCategory,
    ApplicationAnswerCreateRequest,
    ApplicationAnswerDecisionRequest,
    ApplicationAnswerResponse,
    ApplicationAnswerSearchResult,
    ApplicationAnswerUpdateRequest,
)
from app.services.application_answers import (
    AnswerView,
    ApplicationAnswerError,
    approve_application_answer,
    create_application_answer,
    list_candidate_answers,
    reject_application_answer,
    search_candidate_answers,
    update_application_answer,
)

router = APIRouter(tags=["Application Answers"])


def _serialize_view(view: AnswerView) -> ApplicationAnswerResponse:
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


@router.post(
    "",
    response_model=ApplicationAnswerResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new pending application answer",
)
def create_answer(
    payload: ApplicationAnswerCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ApplicationAnswerResponse:
    """Create a pending answer linked to the authenticated user's candidate."""
    require_owned_candidate(db, payload.candidate_id, current_user)
    try:
        view = create_application_answer(
            db,
            candidate_id=payload.candidate_id,
            question=payload.question,
            answer=payload.answer,
            category=payload.category,
            job_context=payload.job_context,
        )
    except ApplicationAnswerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return _serialize_view(view)


@router.get(
    "/candidates/{candidate_id}",
    response_model=list[ApplicationAnswerResponse],
    status_code=status.HTTP_200_OK,
    summary="List candidate application answers",
)
def get_candidate_answers(
    candidate_id: uuid.UUID,
    category: AnswerCategory | None = Query(default=None),
    approval_status: ApprovalStatus | None = Query(default=None),
    include_job_specific: bool = Query(default=True),
    job_context: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ApplicationAnswerResponse]:
    """List answers for an owned candidate with optional filters and pagination."""
    require_owned_candidate(db, candidate_id, current_user)
    try:
        views = list_candidate_answers(
            db,
            candidate_id=candidate_id,
            category=category,
            approval_status=approval_status,
            include_job_specific=include_job_specific,
            job_context=job_context,
            limit=limit,
            offset=offset,
        )
    except ApplicationAnswerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return [_serialize_view(v) for v in views]


@router.get(
    "/candidates/{candidate_id}/search",
    response_model=list[ApplicationAnswerSearchResult],
    status_code=status.HTTP_200_OK,
    summary="Search reusable candidate application answers",
)
def search_answers(
    candidate_id: uuid.UUID,
    question: str | None = Query(default=None),
    category: AnswerCategory | None = Query(default=None),
    job_context: str | None = Query(default=None),
    reusable_only: bool = Query(default=True),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ApplicationAnswerSearchResult]:
    """Search answers for an owned candidate with strict job-scope isolation."""
    require_owned_candidate(db, candidate_id, current_user)
    try:
        hits = search_candidate_answers(
            db,
            candidate_id=candidate_id,
            question=question,
            category=category,
            job_context=job_context,
            reusable_only=reusable_only,
        )
    except ApplicationAnswerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return [
        ApplicationAnswerSearchResult(
            match_score=hit.match_score,
            is_reusable=hit.is_reusable,
            answer=_serialize_view(hit.answer),
        )
        for hit in hits
    ]


@router.patch(
    "/{answer_id}",
    response_model=ApplicationAnswerResponse,
    status_code=status.HTTP_200_OK,
    summary="Update a pending answer or create a revision for an approved answer",
)
def update_answer(
    answer_id: uuid.UUID,
    payload: ApplicationAnswerUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ApplicationAnswerResponse:
    """Safely update an owned answer without overwriting existing approved answers."""
    require_owned_answer(db, answer_id, current_user)
    try:
        view = update_application_answer(
            db,
            answer_id=answer_id,
            candidate_id=payload.candidate_id,
            answer=payload.answer,
            question=payload.question,
            category=payload.category,
            job_context=payload.job_context,
        )
    except ApplicationAnswerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return _serialize_view(view)


@router.post(
    "/{answer_id}/approve",
    response_model=ApplicationAnswerResponse,
    status_code=status.HTTP_200_OK,
    summary="Approve a pending application answer",
)
def approve_answer(
    answer_id: uuid.UUID,
    payload: ApplicationAnswerDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ApplicationAnswerResponse:
    """Approve an owned pending answer; sensitive declarations require explicit_confirmation=true."""
    require_owned_answer(db, answer_id, current_user)
    try:
        view = approve_application_answer(
            db,
            answer_id=answer_id,
            candidate_id=payload.candidate_id,
            explicit_confirmation=payload.explicit_confirmation,
        )
    except ApplicationAnswerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return _serialize_view(view)


@router.post(
    "/{answer_id}/reject",
    response_model=ApplicationAnswerResponse,
    status_code=status.HTTP_200_OK,
    summary="Reject a pending application answer",
)
def reject_answer(
    answer_id: uuid.UUID,
    payload: ApplicationAnswerDecisionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ApplicationAnswerResponse:
    """Reject an owned pending answer while preserving its historical record."""
    require_owned_answer(db, answer_id, current_user)
    try:
        view = reject_application_answer(
            db,
            answer_id=answer_id,
            candidate_id=payload.candidate_id,
        )
    except ApplicationAnswerError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return _serialize_view(view)
