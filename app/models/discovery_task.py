from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin
from app.models.enums import DiscoveryTaskStatus, DiscoveryTriggerMode

JSONType = JSON().with_variant(JSONB(), "postgresql")


class CandidateDiscoveryTask(TimestampMixin, Base):
    """Durable candidate-scoped job discovery task, query log, and schedule state."""

    __tablename__ = "candidate_discovery_tasks"
    __table_args__ = (
        # Prevents duplicate concurrent queued/running tasks for the same candidate.
        Index(
            "uq_candidate_discovery_active_task",
            "candidate_id",
            unique=True,
            postgresql_where=text("status IN ('queued', 'running')"),
            sqlite_where=text("status IN ('queued', 'running')"),
        ),
        Index(
            "ix_candidate_discovery_tasks_cand_created",
            "candidate_id",
            "created_at",
        ),
        Index(
            "ix_candidate_discovery_tasks_status_sched",
            "status",
            "next_scheduled_at",
        ),
        CheckConstraint("queries_count >= 0", name="queries_count_non_neg"),
        CheckConstraint("discovered_urls_count >= 0", name="discovered_urls_non_neg"),
        CheckConstraint("verified_jobs_count >= 0", name="verified_jobs_non_neg"),
        CheckConstraint("matched_jobs_count >= 0", name="matched_jobs_non_neg"),
        CheckConstraint("failed_count >= 0", name="failed_count_non_neg"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    candidate_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("candidates.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    resume_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("resume_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    trigger_mode: Mapped[DiscoveryTriggerMode] = mapped_column(
        Enum(
            DiscoveryTriggerMode,
            name="discovery_trigger_mode",
            values_callable=lambda e: [m.value for m in e],
            native_enum=False,
            validate_strings=True,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=DiscoveryTriggerMode.MANUAL,
        server_default=DiscoveryTriggerMode.MANUAL.value,
    )
    status: Mapped[DiscoveryTaskStatus] = mapped_column(
        Enum(
            DiscoveryTaskStatus,
            name="discovery_task_status",
            values_callable=lambda e: [m.value for m in e],
            native_enum=False,
            validate_strings=True,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=DiscoveryTaskStatus.QUEUED,
        server_default=DiscoveryTaskStatus.QUEUED.value,
    )
    planned_queries: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONType,
        nullable=False,
        default=list,
    )
    sources_used: Mapped[list[str]] = mapped_column(
        JSONType,
        nullable=False,
        default=list,
    )
    assumptions: Mapped[list[str]] = mapped_column(
        JSONType,
        nullable=False,
        default=list,
    )
    queries_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    discovered_urls_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    verified_jobs_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    matched_jobs_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    failed_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    error_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    next_scheduled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    worker_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    attempt_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    max_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=3, server_default=text("3")
    )
    retry_after_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
