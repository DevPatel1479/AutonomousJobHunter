import uuid
from typing import Literal

from pydantic import BaseModel, Field

CertaintyLevel = Literal["high", "medium", "low"]


class ExtractedField(BaseModel):
    """Scalar extracted field retaining certainty and traceability metadata."""

    value: str
    certainty: CertaintyLevel
    source_section: str
    source_text: str


class EducationEntry(BaseModel):
    """Structured education item extracted conservatively from resume text."""

    institution: str | None = None
    degree: str | None = None
    date_range: str | None = None
    details: list[str] = Field(default_factory=list)
    source_section: str = "education"
    source_text: str


class ExperienceEntry(BaseModel):
    """Structured work experience item extracted conservatively from resume text."""

    title: str | None = None
    company: str | None = None
    location: str | None = None
    date_range: str | None = None
    highlights: list[str] = Field(default_factory=list)
    source_section: str = "experience"
    source_text: str


class ProjectEntry(BaseModel):
    """Structured project item extracted conservatively from resume text."""

    name: str | None = None
    date_range: str | None = None
    technologies: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)
    source_section: str = "projects"
    source_text: str


class CertificationEntry(BaseModel):
    """Structured certification item extracted conservatively from resume text."""

    name: str
    issuer: str | None = None
    date: str | None = None
    source_section: str = "certifications"
    source_text: str


class CandidateProfileExtraction(BaseModel):
    """Deterministic structured candidate profile derived from extracted resume text."""

    full_name: ExtractedField | None = None
    email: ExtractedField | None = None
    phone: ExtractedField | None = None
    location: ExtractedField | None = None
    headline: ExtractedField | None = None
    summary: ExtractedField | None = None
    skills: list[str] = Field(default_factory=list)
    skills_source_text: str | None = None
    education: list[EducationEntry] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    certifications: list[CertificationEntry] = Field(default_factory=list)
    detected_sections: list[str] = Field(default_factory=list)
    unmapped_sections: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ResumeProfileExtractionResponse(BaseModel):
    """API response wrapping a deterministic profile extraction for a ResumeVersion.

    Note: `storage_path` and local filesystem paths are intentionally omitted.
    """

    resume_version_id: uuid.UUID
    candidate_id: uuid.UUID
    version_number: int
    extraction_method: Literal["deterministic_v1"]
    profile: CandidateProfileExtraction
