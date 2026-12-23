import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.enums import ApprovalStatus, MemorySource


class CandidateMemoryResponse(BaseModel):
    """Public representation of a CandidateMemory record with provenance."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    candidate_id: uuid.UUID
    resume_version_id: uuid.UUID | None
    category: str
    memory_key: str
    value: str
    source_type: MemorySource
    source_reference: str | None
    confidence: float
    approval_status: ApprovalStatus
    created_at: datetime
    updated_at: datetime


class MemoryConflictGroupResponse(BaseModel):
    """Unresolved conflict group containing distinct values for one memory key."""

    category: str
    memory_key: str
    highest_authority_memory_id: uuid.UUID
    authority_note: str
    memories: list[CandidateMemoryResponse]


class MemoryProposalResponse(BaseModel):
    """Result of generating pending CandidateMemory proposals from a resume version."""

    candidate_id: uuid.UUID
    resume_version_id: uuid.UUID
    version_number: int
    created_count: int
    skipped_duplicate_count: int
    conflict_count: int
    created_memories: list[CandidateMemoryResponse]
    conflicts: list[MemoryConflictGroupResponse]
