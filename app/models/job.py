from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Enum,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin
from app.models.enums import EmploymentType, JobStatus, WorkMode

JSONType = JSON().with_variant(JSONB(), "postgresql")


class Job(TimestampMixin, Base):
    """Normalized job opportunity discovered from a permitted external source."""

    __tablename__ = "jobs"
    __table_args__ = (
        # Unique per (source_name, external_job_id) only when external_job_id is present.
        # Allows distinct sources to reuse the same external ID without collision.
        Index(
            "uq_jobs_source_external_id",
            "source_name",
            "external_job_id",
            unique=True,
            postgresql_where=text("external_job_id IS NOT NULL"),
            sqlite_where=text("external_job_id IS NOT NULL"),
        ),
        # Non-unique: same canonical employer URL may legitimately arrive via multiple sources.
        Index("ix_jobs_source_canonical_url", "source_name", "canonical_url"),
        Index("ix_jobs_status_work_mode", "status", "work_mode"),
        Index("ix_jobs_source_last_seen", "source_name", "last_seen_at"),
        CheckConstraint(
            "experience_min IS NULL OR experience_min >= 0",
            name="experience_min_non_negative",
        ),
        CheckConstraint(
            "experience_max IS NULL OR experience_max >= 0",
            name="experience_max_non_negative",
        ),
        CheckConstraint(
            "experience_min IS NULL OR experience_max IS NULL OR experience_min <= experience_max",
            name="experience_range_valid",
        ),
        CheckConstraint(
            "salary_min IS NULL OR salary_min >= 0",
            name="salary_min_non_negative",
        ),
        CheckConstraint(
            "salary_max IS NULL OR salary_max >= 0",
            name="salary_max_non_negative",
        ),
        CheckConstraint(
            "salary_min IS NULL OR salary_max IS NULL OR salary_min <= salary_max",
            name="salary_range_valid",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    company_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    location: Mapped[str | None] = mapped_column(String(255), nullable=True)
    work_mode: Mapped[WorkMode] = mapped_column(
        Enum(
            WorkMode,
            name="work_mode",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
            native_enum=False,
            validate_strings=True,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=WorkMode.UNKNOWN,
        server_default=WorkMode.UNKNOWN.value,
    )
    employment_type: Mapped[EmploymentType] = mapped_column(
        Enum(
            EmploymentType,
            name="employment_type",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
            native_enum=False,
            validate_strings=True,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=EmploymentType.UNKNOWN,
        server_default=EmploymentType.UNKNOWN.value,
    )
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    required_skills: Mapped[list[str]] = mapped_column(
        JSONType,
        nullable=False,
        default=list,
        server_default=text("'[]'"),
    )
    experience_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    experience_max: Mapped[int | None] = mapped_column(Integer, nullable=True)
    salary_min: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    salary_max: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    salary_currency: Mapped[str | None] = mapped_column(String(3), nullable=True)
    original_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    canonical_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    source_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    external_job_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    first_discovered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    status: Mapped[JobStatus] = mapped_column(
        Enum(
            JobStatus,
            name="job_status",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
            native_enum=False,
            validate_strings=True,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=JobStatus.ACTIVE,
        server_default=JobStatus.ACTIVE.value,
    )

    def __repr__(self) -> str:
        return (
            f"<Job id={self.id!r} source={self.source_name!r} "
            f"status={self.status.value!r}>"
        )
