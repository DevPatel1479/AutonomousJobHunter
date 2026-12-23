from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Enum,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.enums import DiscoveryRunStatus


class DiscoveryRun(Base):
    """Execution audit record for a single job-source discovery run."""

    __tablename__ = "discovery_runs"
    __table_args__ = (
        Index("ix_discovery_runs_source_started", "source_name", "started_at"),
        Index("ix_discovery_runs_status", "status"),
        CheckConstraint("fetched_count >= 0", name="fetched_count_non_negative"),
        CheckConstraint("inserted_count >= 0", name="inserted_count_non_negative"),
        CheckConstraint("updated_count >= 0", name="updated_count_non_negative"),
        CheckConstraint("duplicate_count >= 0", name="duplicate_count_non_negative"),
        CheckConstraint("failed_count >= 0", name="failed_count_non_negative"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    source_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    status: Mapped[DiscoveryRunStatus] = mapped_column(
        Enum(
            DiscoveryRunStatus,
            name="discovery_run_status",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
            native_enum=False,
            validate_strings=True,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=DiscoveryRunStatus.RUNNING,
        server_default=DiscoveryRunStatus.RUNNING.value,
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    fetched_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    inserted_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    updated_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    duplicate_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    failed_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
    error_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    def __repr__(self) -> str:
        return (
            f"<DiscoveryRun id={self.id!r} source={self.source_name!r} "
            f"status={self.status.value!r}>"
        )
