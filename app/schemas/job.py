from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.enums import DiscoveryRunStatus, EmploymentType, JobStatus, WorkMode

_MAX_SKILLS = 100
_MAX_SKILL_LEN = 80
_MAX_DESCRIPTION_LEN = 100_000


def _validate_http_url(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    lower = stripped.lower()
    if not (lower.startswith("http://") or lower.startswith("https://")):
        raise ValueError("URL must use http:// or https:// scheme.")
    return stripped


class NormalizedJobRecord(BaseModel):
    """Validated, source-agnostic job record produced by JobSourceAdapter implementations."""

    title: str = Field(..., min_length=1, max_length=255)
    company_name: str = Field(..., min_length=1, max_length=255)
    location: str | None = Field(default=None, max_length=255)
    work_mode: WorkMode = WorkMode.UNKNOWN
    employment_type: EmploymentType = EmploymentType.UNKNOWN
    description: str | None = Field(default=None, max_length=_MAX_DESCRIPTION_LEN)
    required_skills: list[str] = Field(default_factory=list, max_length=_MAX_SKILLS)
    experience_min: int | None = Field(default=None, ge=0, le=60)
    experience_max: int | None = Field(default=None, ge=0, le=60)
    salary_min: Decimal | None = Field(default=None, ge=0)
    salary_max: Decimal | None = Field(default=None, ge=0)
    salary_currency: str | None = Field(default=None, min_length=3, max_length=3)
    original_url: str | None = Field(default=None, max_length=1024)
    canonical_url: str | None = Field(default=None, max_length=1024)
    source_name: str = Field(..., min_length=1, max_length=100)
    external_job_id: str | None = Field(default=None, max_length=255)
    published_at: datetime | None = None
    expires_at: datetime | None = None

    @field_validator("original_url", "canonical_url")
    @classmethod
    def _check_url_scheme(cls, value: str | None) -> str | None:
        return _validate_http_url(value)

    @field_validator("salary_currency")
    @classmethod
    def _normalize_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        code = value.strip().upper()
        if len(code) != 3 or not code.isalpha():
            raise ValueError("salary_currency must be a 3-letter ISO 4217 code.")
        return code

    @field_validator("source_name")
    @classmethod
    def _normalize_source_name(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("source_name must not be empty.")
        return cleaned

    @field_validator("required_skills")
    @classmethod
    def _validate_skills(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            item = raw.strip()
            if not item:
                continue
            if len(item) > _MAX_SKILL_LEN:
                raise ValueError(
                    f"Skill entries must not exceed {_MAX_SKILL_LEN} characters."
                )
            key = item.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(item)
        return cleaned

    @model_validator(mode="after")
    def _validate_ranges(self) -> NormalizedJobRecord:
        if (
            self.experience_min is not None
            and self.experience_max is not None
            and self.experience_min > self.experience_max
        ):
            raise ValueError("experience_min cannot exceed experience_max.")
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            raise ValueError("salary_min cannot exceed salary_max.")
        if (
            self.published_at is not None
            and self.expires_at is not None
            and self.expires_at < self.published_at
        ):
            raise ValueError("expires_at cannot be earlier than published_at.")
        return self


class JobResponse(BaseModel):
    """Public serialized representation of a stored Job record."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    company_name: str
    location: str | None
    work_mode: WorkMode
    employment_type: EmploymentType
    description: str | None
    required_skills: list[str]
    experience_min: int | None
    experience_max: int | None
    salary_min: Decimal | None
    salary_max: Decimal | None
    salary_currency: str | None
    original_url: str | None
    canonical_url: str | None
    source_name: str
    external_job_id: str | None
    first_discovered_at: datetime
    last_seen_at: datetime
    published_at: datetime | None
    expires_at: datetime | None
    status: JobStatus
    created_at: datetime
    updated_at: datetime


class DiscoveryRunResponse(BaseModel):
    """Public serialized representation of a DiscoveryRun record."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    source_name: str
    status: DiscoveryRunStatus
    started_at: datetime
    completed_at: datetime | None
    fetched_count: int
    inserted_count: int
    updated_count: int
    duplicate_count: int
    failed_count: int
    error_summary: str | None
    created_at: datetime
