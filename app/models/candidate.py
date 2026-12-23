from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.application_answer import ApplicationAnswer
    from app.models.candidate_memory import CandidateMemory
    from app.models.resume_version import ResumeVersion
    from app.models.user import User


class Candidate(TimestampMixin, Base):
    """Core candidate profile owning resume history, memories, and reusable answers."""

    __tablename__ = "candidates"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    # Nullable to preserve any legacy unlinked candidate rows; unique enforces 1:1 per user.
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        unique=True,
        index=True,
    )
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    email: Mapped[str] = mapped_column(
        String(320),
        nullable=False,
        unique=True,
        index=True,
    )
    phone: Mapped[str | None] = mapped_column(String(50), nullable=True)
    location: Mapped[str | None] = mapped_column(String(200), nullable=True)
    headline: Mapped[str | None] = mapped_column(String(255), nullable=True)
    linkedin_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    github_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    portfolio_url: Mapped[str | None] = mapped_column(String(500), nullable=True)

    user: Mapped[User | None] = relationship(back_populates="candidate")

    resume_versions: Mapped[list[ResumeVersion]] = relationship(
        back_populates="candidate",
        cascade="all, delete-orphan",
        order_by="ResumeVersion.version_number.desc()",
    )
    memories: Mapped[list[CandidateMemory]] = relationship(
        back_populates="candidate",
        cascade="all, delete-orphan",
    )
    application_answers: Mapped[list[ApplicationAnswer]] = relationship(
        back_populates="candidate",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Candidate id={self.id!r} email={self.email!r}>"
