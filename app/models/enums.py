from enum import Enum


class ApprovalStatus(str, Enum):
    """Review lifecycle status for candidate memories and reusable answers."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class MemorySource(str, Enum):
    """Provenance category describing where a CandidateMemory originated."""

    RESUME = "resume"
    USER_INPUT = "user_input"
    APPLICATION = "application"
    INFERRED = "inferred"


class WorkMode(str, Enum):
    """Work arrangement classification for a job opportunity."""

    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    UNKNOWN = "unknown"


class EmploymentType(str, Enum):
    """Normalized employment contract type for a job opportunity."""

    FULL_TIME = "full_time"
    PART_TIME = "part_time"
    CONTRACT = "contract"
    INTERNSHIP = "internship"
    FREELANCE = "freelance"
    TEMPORARY = "temporary"
    UNKNOWN = "unknown"


class JobStatus(str, Enum):
    """Lifecycle status of a discovered job opportunity."""

    ACTIVE = "active"
    EXPIRED = "expired"
    CLOSED = "closed"
    ARCHIVED = "archived"


class DiscoveryRunStatus(str, Enum):
    """Execution status of a job discovery run."""

    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class MatchCategory(str, Enum):
    """Deterministic compatibility category for a candidate-job match."""

    STRONG_MATCH = "strong_match"
    GOOD_MATCH = "good_match"
    MODERATE_MATCH = "moderate_match"
    LOW_MATCH = "low_match"
    INSUFFICIENT_DATA = "insufficient_data"


class JobVerificationStatus(str, Enum):
    """Credibility and extraction lifecycle state for a discovered job page."""

    DISCOVERED = "discovered"
    EXTRACTED = "extracted"
    VERIFIED = "verified"
    NEEDS_REVIEW = "needs_review"
    EXPIRED = "expired"
    UNAVAILABLE = "unavailable"
    REJECTED = "rejected"


class DiscoveryTriggerMode(str, Enum):
    """How a candidate-scoped discovery task was initiated."""

    IMMEDIATE = "immediate"
    MANUAL = "manual"
    SCHEDULED = "scheduled"


class DiscoveryTaskStatus(str, Enum):
    """Execution lifecycle state for a durable candidate discovery task."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED_DUPLICATE = "skipped_duplicate"


class CompanyVerificationStatus(str, Enum):
    """Verification lifecycle state for an automatically discovered company/career page."""

    DISCOVERED = "discovered"
    VERIFIED = "verified"
    NEEDS_REVIEW = "needs_review"
    UNAVAILABLE = "unavailable"
    PARTIAL = "partial"
