from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass
from typing import Literal

from fastapi import UploadFile
from pydantic import ValidationError
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.models import (
    ApprovalStatus,
    Candidate,
    CandidateMemory,
    ResumeVersion,
)
from app.schemas.profile import CandidateProfileExtraction
from app.services.application_answers import AnswerView, _to_view as answer_to_view
from app.services.candidate_memory import (
    MemoryConflictGroup,
    _build_conflict_groups,
    _normalize_value,
    build_memory_proposals,
)
from app.services.profile_extraction import extract_candidate_profile
from app.services.resume_comparison import compare_extracted_texts
from app.services.resume_extraction import (
    DocumentEmptyError,
    ResumeExtractionError,
    extract_text_from_file,
)
from app.services.resume_upload import (
    CandidateNotFoundError,
    DuplicateResumeError,
    ResumeStorageError,
    _cleanup_file,
    _resolve_safe_storage_paths,
    _write_file_exclusively,
    read_bounded_upload,
    sanitize_original_filename,
    validate_extension_and_mime,
    validate_file_content,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConsolidatedCandidateProfile:
    """In-memory aggregate loaded via eager queries (zero N+1 queries)."""

    candidate: Candidate
    resume_version_count: int
    latest_active_resume: ResumeVersion | None
    extracted_profile_source: Literal[
        "stored_snapshot",
        "computed_from_raw_text",
        "unavailable",
    ]
    extracted_from_resume_version_id: uuid.UUID | None
    extracted_profile: CandidateProfileExtraction | None
    approved_memories: list[CandidateMemory]
    pending_memories: list[CandidateMemory]
    rejected_memories: list[CandidateMemory]
    unresolved_conflicts: list[MemoryConflictGroup]
    reusable_approved_answers: list[AnswerView]
    incomplete_steps: list[str]


@dataclass(frozen=True)
class ResumePipelineOutcome:
    """Outcome of running the unified resume ingestion workflow in one transaction."""

    candidate_id: uuid.UUID
    resume_version: ResumeVersion
    previous_active_resume_id: uuid.UUID | None
    change_classification: Literal[
        "initial_upload",
        "identical_content",
        "formatting_only",
        "content_changed",
        "not_comparable",
    ]
    text_extraction_status: Literal["completed", "empty"]
    profile_extraction_status: Literal["completed", "skipped_no_text"]
    memory_proposal_status: Literal[
        "completed",
        "skipped_no_text",
        "skipped_no_content_change",
    ]
    extracted_profile: CandidateProfileExtraction | None
    created_memories: list[CandidateMemory]
    skipped_duplicate_memory_count: int
    conflicts: list[MemoryConflictGroup]
    warnings: list[str]


def _select_latest_active_resume(
    versions: list[ResumeVersion],
) -> ResumeVersion | None:
    """Pick the highest version_number among active resumes (never mutates records)."""
    active = [rv for rv in versions if rv.is_active]
    if not active:
        return None
    return max(active, key=lambda rv: rv.version_number)


def _resolve_extracted_profile(
    latest_active: ResumeVersion | None,
) -> tuple[
    Literal["stored_snapshot", "computed_from_raw_text", "unavailable"],
    uuid.UUID | None,
    CandidateProfileExtraction | None,
]:
    if latest_active is None:
        return "unavailable", None, None

    if latest_active.structured_data:
        try:
            profile = CandidateProfileExtraction.model_validate(
                latest_active.structured_data
            )
            return "stored_snapshot", latest_active.id, profile
        except ValidationError:
            logger.warning("Stored structured_data failed schema validation.")

    if latest_active.raw_text and latest_active.raw_text.strip():
        try:
            profile = extract_candidate_profile(latest_active.raw_text)
            return "computed_from_raw_text", latest_active.id, profile
        except ResumeExtractionError:
            return "unavailable", latest_active.id, None

    return "unavailable", latest_active.id, None


def get_consolidated_candidate_profile(
    db: Session,
    candidate_id: uuid.UUID,
) -> ConsolidatedCandidateProfile:
    """Load a consolidated Candidate Intelligence profile with constant query count.

    Uses `selectinload` across resume_versions, memories, and application_answers
    to avoid N+1 queries. Never modifies any database record.
    """
    stmt = (
        select(Candidate)
        .where(Candidate.id == candidate_id)
        .options(
            selectinload(Candidate.resume_versions),
            selectinload(Candidate.memories),
            selectinload(Candidate.application_answers),
        )
    )
    candidate = db.scalar(stmt)
    if candidate is None:
        raise CandidateNotFoundError("Candidate not found.")

    resume_versions = list(candidate.resume_versions)
    latest_active = _select_latest_active_resume(resume_versions)
    profile_source, profile_rv_id, extracted_profile = _resolve_extracted_profile(
        latest_active
    )

    approved_memories: list[CandidateMemory] = []
    pending_memories: list[CandidateMemory] = []
    rejected_memories: list[CandidateMemory] = []

    for memory in sorted(
        candidate.memories,
        key=lambda m: (m.category, m.memory_key, m.created_at),
    ):
        if memory.approval_status is ApprovalStatus.APPROVED:
            approved_memories.append(memory)
        elif memory.approval_status is ApprovalStatus.PENDING:
            pending_memories.append(memory)
        else:
            rejected_memories.append(memory)

    unresolved_conflicts = _build_conflict_groups(list(candidate.memories))

    # Only APPROVED, NON-job-specific answers are reusable across applications.
    reusable_answers: list[AnswerView] = []
    for row in candidate.application_answers:
        if row.approval_status is not ApprovalStatus.APPROVED:
            continue
        view = answer_to_view(row)
        if not view.is_job_specific:
            reusable_answers.append(view)
    reusable_answers.sort(key=lambda v: (v.category.value, v.normalized_question_key))

    incomplete_steps: list[str] = []
    if latest_active is None:
        incomplete_steps.append("upload_active_resume")
    else:
        if not (latest_active.raw_text and latest_active.raw_text.strip()):
            incomplete_steps.append("extract_resume_text")
        if extracted_profile is None:
            incomplete_steps.append("extract_structured_profile")
    if pending_memories:
        incomplete_steps.append("review_pending_memories")
    if unresolved_conflicts:
        incomplete_steps.append("resolve_memory_conflicts")

    return ConsolidatedCandidateProfile(
        candidate=candidate,
        resume_version_count=len(resume_versions),
        latest_active_resume=latest_active,
        extracted_profile_source=profile_source,
        extracted_from_resume_version_id=profile_rv_id,
        extracted_profile=extracted_profile,
        approved_memories=approved_memories,
        pending_memories=pending_memories,
        rejected_memories=rejected_memories,
        unresolved_conflicts=unresolved_conflicts,
        reusable_approved_answers=reusable_answers,
        incomplete_steps=incomplete_steps,
    )


async def process_candidate_resume_pipeline(
    db: Session,
    settings: Settings,
    candidate_id: uuid.UUID,
    upload: UploadFile,
) -> ResumePipelineOutcome:
    """Atomically run: validate -> store -> extract text -> compare -> profile -> propose memories.

    Reuses all existing domain services. Never modifies Candidate fields, never
    auto-approves memories, preserves all historical resume versions and files,
    skips redundant memory proposals on formatting-only/identical changes, and
    rolls back + removes the newly stored file on any database failure.
    """
    # 1. Verify candidate exists before reading/storing any file.
    candidate = db.get(Candidate, candidate_id)
    if candidate is None:
        raise CandidateNotFoundError("Candidate not found.")

    # 2. Reuse upload validation helpers.
    safe_original_filename = sanitize_original_filename(upload.filename)
    extension, canonical_mime = validate_extension_and_mime(
        safe_original_filename,
        upload.content_type,
    )
    content = await read_bounded_upload(upload, settings.max_upload_size_bytes)
    validate_file_content(content, extension, settings.max_upload_size_bytes)

    from app.services.malware_scan import scan_bytes_for_malware

    scan_bytes_for_malware(content, settings)

    # 3. Byte-level deduplication check (scoped per candidate).
    file_hash = hashlib.sha256(content).hexdigest()
    duplicate_exists = db.scalar(
        select(ResumeVersion.id).where(
            ResumeVersion.candidate_id == candidate.id,
            ResumeVersion.file_hash == file_hash,
        )
    )
    if duplicate_exists is not None:
        raise DuplicateResumeError(
            "This exact resume file has already been uploaded for the candidate."
        )

    # 4. Store file exclusively under a server-generated UUID filename.
    relative_storage_path, target_path = _resolve_safe_storage_paths(
        settings.upload_dir,
        candidate.id,
        extension,
    )
    _write_file_exclusively(target_path, content)

    warnings: list[str] = []

    try:
        # Serialize concurrent uploads per candidate on PostgreSQL (no-op on SQLite).
        db.scalar(
            select(Candidate.id)
            .where(Candidate.id == candidate.id)
            .with_for_update()
        )
        # 5. Extract normalized text (handle empty/image-only docs accurately).
        try:
            raw_text = extract_text_from_file(target_path, mime_type=canonical_mime)
            text_status: Literal["completed", "empty"] = "completed"
        except DocumentEmptyError:
            raw_text = ""
            text_status = "empty"
            warnings.append(
                "No extractable text was found in the uploaded file; "
                "profile extraction and memory proposals were skipped."
            )

        # 6. Load previous active resume (if any) and compare extracted texts.
        previous_active = db.scalar(
            select(ResumeVersion)
            .where(
                ResumeVersion.candidate_id == candidate.id,
                ResumeVersion.is_active.is_(True),
            )
            .order_by(ResumeVersion.version_number.desc())
        )
        previous_active_id = previous_active.id if previous_active is not None else None

        if previous_active is None:
            change_classification: Literal[
                "initial_upload",
                "identical_content",
                "formatting_only",
                "content_changed",
                "not_comparable",
            ] = "initial_upload"
        else:
            comparison = compare_extracted_texts(previous_active.raw_text, raw_text)
            change_classification = comparison.classification

        # 7. Deterministic profile extraction (only when text exists).
        extracted_profile: CandidateProfileExtraction | None = None
        structured_snapshot: dict | None = None
        profile_status: Literal["completed", "skipped_no_text"] = "skipped_no_text"

        if text_status == "completed":
            extracted_profile = extract_candidate_profile(raw_text)
            structured_snapshot = extracted_profile.model_dump(mode="json")
            profile_status = "completed"
            warnings.extend(extracted_profile.warnings)

        # 8. Compute next version number & deactivate prior active rows inside one tx.
        current_max_version = db.scalar(
            select(func.coalesce(func.max(ResumeVersion.version_number), 0)).where(
                ResumeVersion.candidate_id == candidate.id
            )
        )
        next_version = int(current_max_version or 0) + 1

        db.execute(
            update(ResumeVersion)
            .where(
                ResumeVersion.candidate_id == candidate.id,
                ResumeVersion.is_active.is_(True),
            )
            .values(is_active=False)
        )

        resume_version = ResumeVersion(
            candidate_id=candidate.id,
            version_number=next_version,
            original_filename=safe_original_filename,
            mime_type=canonical_mime,
            storage_path=relative_storage_path,
            file_hash=file_hash,
            raw_text=raw_text,
            structured_data=structured_snapshot,
            is_active=True,
        )
        db.add(resume_version)
        db.flush()  # Populate resume_version.id inside the active transaction.

        # 9. Load existing memories once (no N+1) and decide on proposals.
        existing_memories = list(
            db.scalars(
                select(CandidateMemory).where(
                    CandidateMemory.candidate_id == candidate.id
                )
            ).all()
        )
        created_memories: list[CandidateMemory] = []
        skipped_duplicates = 0

        if text_status != "completed" or extracted_profile is None:
            memory_status: Literal[
                "completed",
                "skipped_no_text",
                "skipped_no_content_change",
            ] = "skipped_no_text"
        elif change_classification in {"identical_content", "formatting_only"}:
            memory_status = "skipped_no_content_change"
            warnings.append(
                f"Resume text matched the previous active version ({change_classification}); "
                "no new memory proposals were created."
            )
        else:
            memory_status = "completed"
            proposals = build_memory_proposals(extracted_profile, next_version)
            existing_exact_keys = {
                (m.category, m.memory_key, _normalize_value(m.value))
                for m in existing_memories
            }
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
                    candidate_id=candidate.id,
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

        if created_memories:
            db.flush()
            created_ids = [mem.id for mem in created_memories]
            db.commit()
            db.refresh(resume_version)
            created_memories = list(
                db.scalars(
                    select(CandidateMemory).where(CandidateMemory.id.in_(created_ids))
                ).all()
            )
        else:
            db.commit()
            db.refresh(resume_version)

        conflicts = _build_conflict_groups(existing_memories + created_memories)

        return ResumePipelineOutcome(
            candidate_id=candidate.id,
            resume_version=resume_version,
            previous_active_resume_id=previous_active_id,
            change_classification=change_classification,
            text_extraction_status=text_status,
            profile_extraction_status=profile_status,
            memory_proposal_status=memory_status,
            extracted_profile=extracted_profile,
            created_memories=created_memories,
            skipped_duplicate_memory_count=skipped_duplicates,
            conflicts=conflicts,
            warnings=warnings,
        )
    except IntegrityError as exc:
        db.rollback()
        _cleanup_file(target_path)
        logger.warning("Resume pipeline integrity conflict: %s", type(exc).__name__)
        raise DuplicateResumeError(
            "Resume processing conflicted with an existing version. Please retry."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        _cleanup_file(target_path)
        logger.error("Resume pipeline database failure: %s", type(exc).__name__)
        raise ResumeStorageError("Failed to process and save resume data.") from exc
    except Exception:
        db.rollback()
        _cleanup_file(target_path)
        raise
