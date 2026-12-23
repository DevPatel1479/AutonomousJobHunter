from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    Enum,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.models.enums import ApprovalStatus, MemorySource

if TYPE_CHECKING:
    from app.models.candidate import Candidate
    from app.models.resume_version import ResumeVersion


class CandidateMemory(TimestampMixin, Base):
    """Atomic candidate fact/preference with provenance, confidence, and approval state."""

    __tablename__ = "candidate_memories"
    __table_args__ = (
        CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name="confidence_range",
        ),
        Index("ix_candidate_memories_candidate_status", "candidate_id", "approval_status"),
        Index(
            "ix_candidate_memories_candidate_category_key",
            "candidate_id",
            "category",
            "memory_key",
        ),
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
        index=True,
    )
    category: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    memory_key: Mapped[str] = mapped_column(String(150), nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    source_type: Mapped[MemorySource] = mapped_column(
        Enum(
            MemorySource,
            name="memory_source",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
            native_enum=False,
            validate_strings=True,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
    )
    source_reference: Mapped[str | None] = mapped_column(String(255), nullable=True)
    confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=1.0,
        server_default=text("1.0"),
    )
    approval_status: Mapped[ApprovalStatus] = mapped_column(
        Enum(
            ApprovalStatus,
            name="approval_status",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
            native_enum=False,
            validate_strings=True,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=ApprovalStatus.PENDING,
        server_default=ApprovalStatus.PENDING.value,
    )

    candidate: Mapped[Candidate] = relationship(back_populates="memories")
    resume_version: Mapped[ResumeVersion | None] = relationship(
        back_populates="memories",
    )

    def __repr__(self) -> str:
        return (
            f"<CandidateMemory id={self.id!r} key={self.memory_key!r} "
            f"status={self.approval_status.value!r}>"
        )
