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
