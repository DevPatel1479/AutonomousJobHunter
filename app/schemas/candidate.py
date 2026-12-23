import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.answer import ApplicationAnswerResponse
from app.schemas.memory import (
    CandidateMemoryResponse,
    MemoryConflictGroupResponse,
)
from app.schemas.profile import CandidateProfileExtraction


class CandidateCreateRequest(BaseModel):
    """Request payload for an authenticated user creating their candidate profile."""

    full_name: str = Field(..., min_length=1, max_length=200)
    email: str = Field(..., min_length=3, max_length=320)
    phone: str | None = Field(default=None, max_length=50)
    location: str | None = Field(default=None, max_length=200)
    headline: str | None = Field(default=None, max_length=255)
    linkedin_url: str | None = Field(default=None, max_length=500)
    github_url: str | None = Field(default=None, max_length=500)
    portfolio_url: str | None = Field(default=None, max_length=500)


class CandidateInfoResponse(BaseModel):
    """Authoritative candidate profile fields stored in the candidates table."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    full_name: str
    email: str
    phone: str | None
    location: str | None
    headline: str | None
    linkedin_url: str | None
    github_url: str | None
    portfolio_url: str | None
    created_at: datetime
    updated_at: datetime


class ResumeMetadataSummary(BaseModel):
    """Safe resume version metadata omitting raw_text and storage_path."""

    id: uuid.UUID
    version_number: int
    label: str | None
    original_filename: str
    mime_type: str
    file_hash: str
    is_active: bool
    has_extracted_text: bool
    has_structured_profile: bool
    created_at: datetime
    updated_at: datetime


class ProfileProcessingStatus(BaseModel):
    """Transparent summary of which Candidate Intelligence steps have completed."""

    has_resume: bool
    has_extracted_text: bool
    has_structured_profile: bool
    has_approved_memories: bool
    has_pending_memories: bool
    has_rejected_memories: bool
    has_unresolved_conflicts: bool
    has_reusable_answers: bool
    incomplete_steps: list[str]


class CandidateIntelligenceProfileResponse(BaseModel):
    """Consolidated candidate profile clearly separating authority and review states.

    Note: `raw_text`, `storage_path`, and absolute filesystem paths are omitted.
    """

    candidate: CandidateInfoResponse
    resume_version_count: int
    latest_active_resume: ResumeMetadataSummary | None
    extracted_profile_source: Literal[
        "stored_snapshot",
        "computed_from_raw_text",
        "unavailable",
    ]
    extracted_from_resume_version_id: uuid.UUID | None
    extracted_profile: CandidateProfileExtraction | None
    approved_memories: list[CandidateMemoryResponse]
    pending_memories: list[CandidateMemoryResponse]
    rejected_memories: list[CandidateMemoryResponse]
    unresolved_conflicts: list[MemoryConflictGroupResponse]
    reusable_approved_answers: list[ApplicationAnswerResponse]
    processing_status: ProfileProcessingStatus


class ResumePipelineResultResponse(BaseModel):
    """Result of the atomic upload -> extract -> compare -> profile -> memory workflow."""

    candidate_id: uuid.UUID
    resume: ResumeMetadataSummary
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
    created_memory_count: int
    skipped_duplicate_memory_count: int
    conflict_count: int
    created_memories: list[CandidateMemoryResponse]
    conflicts: list[MemoryConflictGroupResponse]
    warnings: list[str]
