from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import Enum, ForeignKey, Index, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.models.enums import ApprovalStatus

if TYPE_CHECKING:
    from app.models.candidate import Candidate


class ApplicationAnswer(TimestampMixin, Base):
    """Reusable job application Q&A pair scoped to a candidate with approval state."""

    __tablename__ = "application_answers"
    __table_args__ = (
        Index(
            "ix_application_answers_candidate_status",
            "candidate_id",
            "approval_status",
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
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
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

    candidate: Mapped[Candidate] = relationship(back_populates="application_answers")

    def __repr__(self) -> str:
        return (
            f"<ApplicationAnswer id={self.id!r} candidate_id={self.candidate_id!r} "
            f"status={self.approval_status.value!r}>"
        )
