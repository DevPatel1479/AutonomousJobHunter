from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import EmploymentType, JobStatus, MatchCategory, WorkMode

DimensionStatus = Literal["matched", "partial", "mismatch", "unknown"]


class DimensionEvaluation(BaseModel):
    """Transparent result for a single matching dimension."""

    status: DimensionStatus
    score: float | None = Field(default=None, ge=0.0, le=100.0)
    weight: float = Field(..., ge=0.0)
    normalized_weight: float = Field(default=0.0, ge=0.0, le=100.0)
    assessment: str


class MatchExplanation(BaseModel):
    """Structured human-readable explanation for a deterministic match score."""

    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    experience_assessment: str
    location_work_mode_assessment: str
    education_assessment: str
    employment_type_assessment: str
    relevance_assessment: str
    positive_reasons: list[str] = Field(default_factory=list)
    potential_concerns: list[str] = Field(default_factory=list)
    unknown_information: list[str] = Field(default_factory=list)
    note: str = (
        "Deterministic compatibility score based only on available evidence. "
        "It is not a probability of getting hired."
    )


class JobSummary(BaseModel):
    """Compact job summary embedded inside match responses."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    company_name: str
    location: str | None
    work_mode: WorkMode
    employment_type: EmploymentType
    salary_min: Decimal | None
    salary_max: Decimal | None
    salary_currency: str | None
    original_url: str | None
    source_name: str
    status: JobStatus
    published_at: datetime | None
    last_seen_at: datetime


class CandidateJobMatchResponse(BaseModel):
    """Public response payload for a persisted candidate-job match."""

    id: uuid.UUID
    candidate_id: uuid.UUID
    job_id: uuid.UUID
    overall_score: Decimal | None
    match_category: MatchCategory
    completeness_score: Decimal
    algorithm_version: str
    dimension_scores: dict[str, DimensionEvaluation]
    explanation: MatchExplanation
    job: JobSummary
    created_at: datetime
    updated_at: datetime


class MatchRunRequest(BaseModel):
    """Bounded parameters for calculating/refreshing matches."""

    max_jobs: int = Field(default=50, ge=1, le=200)
    source_name: str | None = Field(default=None, max_length=100)


class MatchRunSummaryResponse(BaseModel):
    """Summary counters returned after executing a bounded matching run."""

    candidate_id: uuid.UUID
    evaluated_count: int
    created_count: int
    updated_count: int
    unchanged_count: int
    failed_count: int
    algorithm_version: str
