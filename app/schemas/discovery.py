from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import (
    DiscoveryTaskStatus,
    DiscoveryTriggerMode,
    EmploymentType,
    WorkMode,
)
from app.schemas.match import CandidateJobMatchResponse


class DiscoveryStartRequest(BaseModel):
    """Bounded parameters for manual candidate-driven discovery."""

    max_queries: int | None = Field(default=None, ge=1, le=15)
    use_semantic: bool | None = None
    run_immediately: bool = Field(
        default=True,
        description="Execute synchronously inside the request or leave queued.",
    )


class DiscoveryTaskResponse(BaseModel):
    """Public audit view of a candidate discovery task."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    candidate_id: uuid.UUID
    resume_version_id: uuid.UUID | None
    trigger_mode: DiscoveryTriggerMode
    status: DiscoveryTaskStatus
    planned_queries: list[dict[str, Any]]
    sources_used: list[str]
    assumptions: list[str]
    queries_count: int
    discovered_urls_count: int
    verified_jobs_count: int
    matched_jobs_count: int
    failed_count: int
    error_summary: str | None
    started_at: datetime | None
    completed_at: datetime | None
    next_scheduled_at: datetime | None
    created_at: datetime
    updated_at: datetime


class DiscoveryStatusResponse(BaseModel):
    """Current discovery status and schedule state for the authenticated candidate."""

    candidate_id: uuid.UUID
    has_active_task: bool
    latest_task: DiscoveryTaskResponse | None
    next_scheduled_at: datetime | None
    scheduler_enabled: bool
    schedule_interval_hours: int


class SearchPlanQueryResponse(BaseModel):
    query_text: str
    keywords: str
    role_title: str | None
    location: str | None
    work_mode: WorkMode | None
    rationale: str
    priority: int


class SearchPlanResponse(BaseModel):
    """Explainable resume-driven search strategy preview for a candidate."""

    candidate_id: uuid.UUID
    experience_level: str
    professional_skills: list[str]
    internship_or_freelance_skills: list[str]
    project_skills: list[str]
    unverified_skills: list[str]
    queries: list[SearchPlanQueryResponse]
    assumptions: list[str]


class DiscoveryPreferencesRequest(BaseModel):
    """Explicit candidate-approved search preferences persisted as CandidateMemory."""

    desired_roles: list[str] | None = Field(default=None, max_length=10)
    preferred_locations: list[str] | None = Field(default=None, max_length=10)
    preferred_work_modes: list[WorkMode] | None = Field(default=None, max_length=3)
    preferred_employment_types: list[EmploymentType] | None = Field(default=None, max_length=6)
    willing_to_relocate: bool | None = None


class DiscoveryPreferencesResponse(BaseModel):
    candidate_id: uuid.UUID
    saved_keys: list[str]
    search_plan: SearchPlanResponse


class RecommendedJobResponse(BaseModel):
    """Personalized feed entry combining job metadata and hybrid match provenance."""

    match: CandidateJobMatchResponse
    freshness_hours: float | None
    original_application_url: str | None
    verification_note: str
