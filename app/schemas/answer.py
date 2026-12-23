import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

from app.models.enums import ApprovalStatus


class AnswerCategory(str, Enum):
    """Supported categories for candidate application answers."""

    PERSONAL_INFORMATION = "personal_information"
    PROFESSIONAL_EXPERIENCE = "professional_experience"
    TECHNICAL_SKILLS = "technical_skills"
    EDUCATION = "education"
    CURRENT_COMPENSATION = "current_compensation"
    EXPECTED_COMPENSATION = "expected_compensation"
    NOTICE_PERIOD = "notice_period"
    AVAILABILITY = "availability"
    WORK_PREFERENCES = "work_preferences"
    ELIGIBILITY_WORK_AUTHORIZATION = "eligibility_work_authorization"
    JOB_SPECIFIC_MOTIVATION = "job_specific_motivation"
    CUSTOM_QUESTIONS = "custom_questions"


class ApplicationAnswerCreateRequest(BaseModel):
    """Request payload to store a new pending application answer."""

    candidate_id: uuid.UUID
    question: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field(..., min_length=1, max_length=10000)
    category: AnswerCategory = AnswerCategory.CUSTOM_QUESTIONS
    job_context: str | None = Field(default=None, max_length=60)


class ApplicationAnswerUpdateRequest(BaseModel):
    """Request payload to update a pending answer or propose a revision to an approved one."""

    candidate_id: uuid.UUID
    answer: str = Field(..., min_length=1, max_length=10000)
    question: str | None = Field(default=None, min_length=1, max_length=2000)
    category: AnswerCategory | None = None
    job_context: str | None = Field(default=None, max_length=60)


class ApplicationAnswerDecisionRequest(BaseModel):
    """Request payload for approving or rejecting a pending application answer."""

    candidate_id: uuid.UUID
    explicit_confirmation: bool = False


class ApplicationAnswerResponse(BaseModel):
    """Validated public representation of an ApplicationAnswer."""

    id: uuid.UUID
    candidate_id: uuid.UUID
    question: str
    normalized_question_key: str
    answer: str
    category: AnswerCategory
    is_job_specific: bool
    job_context: str | None
    is_sensitive: bool
    requires_explicit_confirmation: bool
    approval_status: ApprovalStatus
    superseded_answer_id: uuid.UUID | None = None
    created_at: datetime
    updated_at: datetime


class ApplicationAnswerSearchResult(BaseModel):
    """Search hit pairing an answer with its match score and reuse flag."""

    match_score: float
    is_reusable: bool
    answer: ApplicationAnswerResponse
