from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import ResumeVersion
from app.schemas.profile import CandidateProfileExtraction
from app.services.profile_extraction import extract_candidate_profile
from app.services.resume_comparison import (
    TextComparisonResult,
    compare_extracted_texts,
)
from app.services.resume_extraction import (
    ResumeExtractionError,
    extract_text_from_file,
    resolve_stored_resume_path,
)

logger = logging.getLogger(__name__)


class ResumeNotFoundError(ResumeExtractionError):
    status_code = 404


class CrossCandidateComparisonError(ResumeExtractionError):
    status_code = 400


class ExtractionPersistenceError(ResumeExtractionError):
    status_code = 500


@dataclass(frozen=True)
class ResumeVersionComparison:
    """Comparison summary for two stored ResumeVersion records of one candidate."""

    candidate_id: uuid.UUID
    base_version_id: uuid.UUID
    base_version_number: int
    target_version_id: uuid.UUID
    target_version_number: int
    file_hashes_match: bool
    text_comparison: TextComparisonResult


@dataclass(frozen=True)
class ResumeProfileResult:
    """Structured deterministic profile result paired with ResumeVersion metadata."""

    resume_version_id: uuid.UUID
    candidate_id: uuid.UUID
    version_number: int
    profile: CandidateProfileExtraction


def extract_and_store_resume_text(
    db: Session,
    settings: Settings,
    resume_version_id: uuid.UUID,
) -> ResumeVersion:
    """Orchestrate text extraction and persist raw_text for one ResumeVersion.

    Updates only the targeted historical ResumeVersion record and never modifies
    stored files or other versions.
    """
    resume_version = db.get(ResumeVersion, resume_version_id)
    if resume_version is None:
        raise ResumeNotFoundError("Resume version not found.")

    target_path = resolve_stored_resume_path(
        upload_dir=settings.upload_dir,
        storage_path=resume_version.storage_path,
    )

    extracted_text = extract_text_from_file(
        file_path=target_path,
        mime_type=resume_version.mime_type,
    )

    try:
        resume_version.raw_text = extracted_text
        db.commit()
        db.refresh(resume_version)
        return resume_version
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to persist extracted resume text: %s", type(exc).__name__)
        raise ExtractionPersistenceError(
            "Failed to save extracted resume text."
        ) from exc


def compare_resume_versions(
    db: Session,
    base_version_id: uuid.UUID,
    target_version_id: uuid.UUID,
) -> ResumeVersionComparison:
    """Compare two ResumeVersion records belonging to the same candidate.

    Read-only operation: never modifies database records or stored files, and
    keeps byte-level file hash comparison separate from extracted-text comparison.
    """
    base_version = db.get(ResumeVersion, base_version_id)
    if base_version is None:
        raise ResumeNotFoundError("Base resume version not found.")

    target_version = db.get(ResumeVersion, target_version_id)
    if target_version is None:
        raise ResumeNotFoundError("Target resume version not found.")

    if base_version.candidate_id != target_version.candidate_id:
        raise CrossCandidateComparisonError(
            "Cannot compare resume versions belonging to different candidates."
        )

    text_comparison = compare_extracted_texts(
        base_text=base_version.raw_text,
        target_text=target_version.raw_text,
    )

    return ResumeVersionComparison(
        candidate_id=base_version.candidate_id,
        base_version_id=base_version.id,
        base_version_number=base_version.version_number,
        target_version_id=target_version.id,
        target_version_number=target_version.version_number,
        file_hashes_match=base_version.file_hash == target_version.file_hash,
        text_comparison=text_comparison,
    )


def extract_candidate_profile_from_resume(
    db: Session,
    resume_version_id: uuid.UUID,
) -> ResumeProfileResult:
    """Load a ResumeVersion's extracted raw_text and return a structured profile.

    Read-only operation: never modifies Candidate, CandidateMemory, ResumeVersion,
    or stored files.
    """
    resume_version = db.get(ResumeVersion, resume_version_id)
    if resume_version is None:
        raise ResumeNotFoundError("Resume version not found.")

    profile = extract_candidate_profile(resume_version.raw_text)

    return ResumeProfileResult(
        resume_version_id=resume_version.id,
        candidate_id=resume_version.candidate_id,
        version_number=resume_version.version_number,
        profile=profile,
    )
