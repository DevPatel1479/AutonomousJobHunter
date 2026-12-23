import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class ResumeUploadResponse(BaseModel):
    """Validated response payload returned after a resume upload succeeds.

    Note: `storage_path` is intentionally omitted so internal filesystem layout
    is never exposed to API clients.
    """

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    candidate_id: uuid.UUID
    version_number: int
    original_filename: str
    mime_type: str
    file_hash: str
    is_active: bool
    created_at: datetime
    updated_at: datetime


class ResumeExtractionResponse(BaseModel):
    """Validated response payload returned after extracting resume text.

    Note: `storage_path` and absolute local paths are intentionally omitted.
    """

    resume_version_id: uuid.UUID
    candidate_id: uuid.UUID
    version_number: int
    extraction_status: Literal["completed"]
    character_count: int
    word_count: int
    line_count: int
    raw_text: str
    updated_at: datetime


class ResumeComparisonResponse(BaseModel):
    """Validated response comparing two resume versions of the same candidate.

    Byte-level file comparison (`file_hashes_match`) is kept distinct from
    extracted-text comparison (`classification`, normalized content hashes).
    Local storage paths and raw resume contents are intentionally omitted.
    """

    candidate_id: uuid.UUID
    base_version_id: uuid.UUID
    base_version_number: int
    target_version_id: uuid.UUID
    target_version_number: int
    file_hashes_match: bool
    classification: Literal[
        "identical_content",
        "formatting_only",
        "content_changed",
        "not_comparable",
    ]
    base_content_hash: str | None
    target_content_hash: str | None
    base_text_available: bool
    target_text_available: bool
    added_lines: int
    removed_lines: int
    changed_line_count: int
    similarity_ratio: float | None
