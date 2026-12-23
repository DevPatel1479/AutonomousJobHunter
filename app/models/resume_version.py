from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.candidate import Candidate
    from app.models.candidate_memory import CandidateMemory

# Native JSONB on PostgreSQL, standard JSON on SQLite for lightweight local tests.
JSONType = JSON().with_variant(JSONB(), "postgresql")


class ResumeVersion(TimestampMixin, Base):
    """Immutable historical snapshot of a candidate's uploaded and extracted resume."""

    __tablename__ = "resume_versions"
    __table_args__ = (
        UniqueConstraint("candidate_id", "version_number"),
        CheckConstraint("version_number >= 1", name="version_number_positive"),
        Index("ix_resume_versions_candidate_active", "candidate_id", "is_active"),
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
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str | None] = mapped_column(String(150), nullable=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False)
    storage_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    structured_data: Mapped[dict[str, Any] | None] = mapped_column(
        JSONType,
        nullable=True,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )

    candidate: Mapped[Candidate] = relationship(back_populates="resume_versions")
    memories: Mapped[list[CandidateMemory]] = relationship(
        back_populates="resume_version",
    )

    def __repr__(self) -> str:
        return (
            f"<ResumeVersion id={self.id!r} candidate_id={self.candidate_id!r} "
            f"v={self.version_number}>"
        )
