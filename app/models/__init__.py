"""SQLAlchemy ORM models for Autonomous Job Hunter."""

from app.models.application_answer import ApplicationAnswer
from app.models.candidate import Candidate
from app.models.candidate_job_match import CandidateJobMatch
from app.models.candidate_memory import CandidateMemory
from app.models.discovered_company import DiscoveredCompany
from app.models.discovery_run import DiscoveryRun
from app.models.discovery_task import CandidateDiscoveryTask
from app.models.enums import (
    ApprovalStatus,
    CompanyVerificationStatus,
    DiscoveryRunStatus,
    DiscoveryTaskStatus,
    DiscoveryTriggerMode,
    EmploymentType,
    JobStatus,
    JobVerificationStatus,
    MatchCategory,
    MemorySource,
    WorkMode,
)
from app.models.job import Job
from app.models.resume_version import ResumeVersion
from app.models.user import User

__all__ = [
    "ApplicationAnswer",
    "ApprovalStatus",
    "Candidate",
    "CandidateDiscoveryTask",
    "CandidateJobMatch",
    "CandidateMemory",
    "CompanyVerificationStatus",
    "DiscoveredCompany",
    "DiscoveryRun",
    "DiscoveryRunStatus",
    "DiscoveryTaskStatus",
    "DiscoveryTriggerMode",
    "EmploymentType",
    "Job",
    "JobStatus",
    "JobVerificationStatus",
    "MatchCategory",
    "MemorySource",
    "ResumeVersion",
    "User",
    "WorkMode",
]
