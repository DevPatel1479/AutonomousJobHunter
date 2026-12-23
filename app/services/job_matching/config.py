from __future__ import annotations

from dataclasses import dataclass

ALGORITHM_VERSION = "deterministic_v1"


@dataclass(frozen=True)
class MatchingWeights:
    """Configurable maximum weights for each compatibility dimension (sum = 100)."""

    skills: float = 40.0
    experience: float = 20.0
    relevance: float = 15.0
    location_work_mode: float = 10.0
    education: float = 10.0
    employment_type: float = 5.0

    @property
    def total(self) -> float:
        return (
            self.skills
            + self.experience
            + self.relevance
            + self.location_work_mode
            + self.education
            + self.employment_type
        )


@dataclass(frozen=True)
class MatchThresholds:
    """Configurable minimum normalized score thresholds for match categories."""

    strong_match: float = 80.0
    good_match: float = 65.0
    moderate_match: float = 45.0


@dataclass(frozen=True)
class MatchingConfig:
    """Top-level configuration controlling deterministic scoring and categories."""

    weights: MatchingWeights = MatchingWeights()
    thresholds: MatchThresholds = MatchThresholds()
    algorithm_version: str = ALGORITHM_VERSION


DEFAULT_MATCHING_CONFIG = MatchingConfig()
