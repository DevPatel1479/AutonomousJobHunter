from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SemanticStatus = Literal[
    "available",
    "disabled",
    "model_not_installed",
    "error",
]
RelationshipCategory = Literal[
    "skills",
    "experience",
    "projects",
    "title",
    "overall",
]
SemanticRelevanceLabel = Literal[
    "strong",
    "moderate",
    "weak",
    "unrelated",
    "insufficient_evidence",
]
DeterministicAlignment = Literal[
    "supports",
    "conflicts",
    "neutral",
    "unavailable",
]


class SemanticPairEvidence(BaseModel):
    """Compact semantic comparison evidence with bounded, redacted excerpts."""

    category: RelationshipCategory
    similarity_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    label: SemanticRelevanceLabel
    candidate_excerpt: str | None = Field(default=None, max_length=200)
    job_excerpt: str | None = Field(default=None, max_length=200)


class SemanticMatchAssessment(BaseModel):
    """Explicit semantic evaluation status, scores, and limitations."""

    status: SemanticStatus
    model_name: str
    model_version: str
    overall_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    relationship_scores: dict[str, float | None] = Field(default_factory=dict)
    evidence: list[SemanticPairEvidence] = Field(default_factory=list)
    deterministic_alignment: DeterministicAlignment = "unavailable"
    score_delta: float | None = None
    score_change_reason: str | None = None
    limitations: list[str] = Field(default_factory=list)
    error_detail: str | None = None


class SemanticStatusResponse(BaseModel):
    """Public diagnostic response describing local semantic model availability."""

    enabled: bool
    status: SemanticStatus
    model_name: str
    device: str
    loaded: bool
    local_files_only: bool
    detail: str
