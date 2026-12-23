import uuid

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_current_user,
    require_owned_candidate,
    require_owned_resume_version,
)
from app.core.config import Settings, get_settings
from app.core.rate_limit import resume_processing_rate_limit
from app.db.session import get_db
from app.models import User
from app.schemas.profile import ResumeProfileExtractionResponse
from app.schemas.resume import (
    ResumeComparisonResponse,
    ResumeExtractionResponse,
    ResumeUploadResponse,
)
from app.services.malware_scan import MalwareScanError
from app.services.resume_extraction import ResumeExtractionError
from app.services.resume_processing import (
    compare_resume_versions,
    extract_and_store_resume_text,
    extract_candidate_profile_from_resume,
)
from app.services.resume_upload import ResumeUploadError, save_resume_upload

router = APIRouter(tags=["Resumes"])


@router.post(
    "/upload",
    response_model=ResumeUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a candidate resume (PDF or DOCX)",
    dependencies=[Depends(resume_processing_rate_limit)],
)
async def upload_resume(
    candidate_id: uuid.UUID = Form(...),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ResumeUploadResponse:
    """Validate and store a PDF or DOCX resume linked to the authenticated user's candidate."""
    require_owned_candidate(db, candidate_id, current_user)
    try:
        resume_version = await save_resume_upload(
            db=db,
            settings=settings,
            candidate_id=candidate_id,
            upload=file,
        )
    except (ResumeUploadError, MalwareScanError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return ResumeUploadResponse.model_validate(resume_version)


@router.get(
    "/compare",
    response_model=ResumeComparisonResponse,
    status_code=status.HTTP_200_OK,
    summary="Compare two resume versions for content changes",
)
def compare_resumes(
    base_version_id: uuid.UUID = Query(...),
    target_version_id: uuid.UUID = Query(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ResumeComparisonResponse:
    """Compare extracted text of two owned resume versions."""
    require_owned_resume_version(db, base_version_id, current_user)
    require_owned_resume_version(db, target_version_id, current_user)
    try:
        result = compare_resume_versions(
            db=db,
            base_version_id=base_version_id,
            target_version_id=target_version_id,
        )
    except ResumeExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    tc = result.text_comparison
    return ResumeComparisonResponse(
        candidate_id=result.candidate_id,
        base_version_id=result.base_version_id,
        base_version_number=result.base_version_number,
        target_version_id=result.target_version_id,
        target_version_number=result.target_version_number,
        file_hashes_match=result.file_hashes_match,
        classification=tc.classification,
        base_content_hash=tc.base_content_hash,
        target_content_hash=tc.target_content_hash,
        base_text_available=tc.base_text_available,
        target_text_available=tc.target_text_available,
        added_lines=tc.added_lines,
        removed_lines=tc.removed_lines,
        changed_line_count=tc.changed_line_count,
        similarity_ratio=tc.similarity_ratio,
    )


@router.post(
    "/{resume_version_id}/extract",
    response_model=ResumeExtractionResponse,
    status_code=status.HTTP_200_OK,
    summary="Extract text from a stored resume version",
    dependencies=[Depends(resume_processing_rate_limit)],
)
def extract_resume_text(
    resume_version_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ResumeExtractionResponse:
    """Extract and normalize text from an owned PDF/DOCX resume version."""
    require_owned_resume_version(db, resume_version_id, current_user)
    try:
        resume_version = extract_and_store_resume_text(
            db=db,
            settings=settings,
            resume_version_id=resume_version_id,
        )
    except ResumeExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    raw_text = resume_version.raw_text
    return ResumeExtractionResponse(
        resume_version_id=resume_version.id,
        candidate_id=resume_version.candidate_id,
        version_number=resume_version.version_number,
        extraction_status="completed",
        character_count=len(raw_text),
        word_count=len(raw_text.split()),
        line_count=len(raw_text.splitlines()) if raw_text else 0,
        raw_text=raw_text,
        updated_at=resume_version.updated_at,
    )


@router.post(
    "/{resume_version_id}/extract-profile",
    response_model=ResumeProfileExtractionResponse,
    status_code=status.HTTP_200_OK,
    summary="Extract structured candidate profile from a resume version",
    dependencies=[Depends(resume_processing_rate_limit)],
)
def extract_resume_profile(
    resume_version_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ResumeProfileExtractionResponse:
    """Deterministically extract structured profile fields from an owned resume version."""
    require_owned_resume_version(db, resume_version_id, current_user)
    try:
        result = extract_candidate_profile_from_resume(
            db=db,
            resume_version_id=resume_version_id,
        )
    except ResumeExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return ResumeProfileExtractionResponse(
        resume_version_id=result.resume_version_id,
        candidate_id=result.candidate_id,
        version_number=result.version_number,
        extraction_method="deterministic_v1",
        profile=result.profile,
    )
