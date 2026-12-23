from __future__ import annotations

import uuid
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Enum,
    ForeignKey,
    Index,
    Numeric,
    String,
    UniqueConstraint,
    Uuid,
    false,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.models.enums import MatchCategory

if TYPE_CHECKING:
    from app.models.candidate import Candidate
    from app.models.job import Job

JSONType = JSON().with_variant(JSONB(), "postgresql")


class CandidateJobMatch(TimestampMixin, Base):
    """Persisted deterministic compatibility evaluation for one candidate and job."""

    __tablename__ = "candidate_job_matches"
    __table_args__ = (
        UniqueConstraint(
            "candidate_id",
            "job_id",
            name="uq_candidate_job_matches_candidate_job",
        ),
        Index(
            "ix_candidate_job_matches_candidate_score",
            "candidate_id",
            "overall_score",
        ),
        Index(
            "ix_candidate_job_matches_candidate_category",
            "candidate_id",
            "match_category",
        ),
        CheckConstraint(
            "overall_score IS NULL OR (overall_score >= 0.00 AND overall_score <= 100.00)",
            name="overall_score_range",
        ),
        CheckConstraint(
            "deterministic_score IS NULL OR (deterministic_score >= 0.00 AND deterministic_score <= 100.00)",
            name="deterministic_score_range",
        ),
        CheckConstraint(
            "semantic_score IS NULL OR (semantic_score >= 0.00 AND semantic_score <= 100.00)",
            name="semantic_score_range",
        ),
        CheckConstraint(
            "completeness_score >= 0.00 AND completeness_score <= 100.00",
            name="completeness_score_range",
        ),
        CheckConstraint(
            "scoring_method IN ('deterministic', 'hybrid', 'deterministic_fallback')",
            name="scoring_method_valid",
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
    job_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    overall_score: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 2),
        nullable=True,
    )
    match_category: Mapped[MatchCategory] = mapped_column(
        Enum(
            MatchCategory,
            name="match_category",
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
            native_enum=False,
            validate_strings=True,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=MatchCategory.INSUFFICIENT_DATA,
        server_default=MatchCategory.INSUFFICIENT_DATA.value,
    )
    completeness_score: Mapped[Decimal] = mapped_column(
        Numeric(5, 2),
        nullable=False,
        default=Decimal("0.00"),
    )
    dimension_scores: Mapped[dict[str, Any]] = mapped_column(
        JSONType,
        nullable=False,
        default=dict,
    )
    explanation: Mapped[dict[str, Any]] = mapped_column(
        JSONType,
        nullable=False,
        default=dict,
    )
    algorithm_version: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="deterministic_v1",
    )
    deterministic_score: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 2),
        nullable=True,
    )
    semantic_score: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 2),
        nullable=True,
    )
    scoring_method: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="deterministic",
        server_default="deterministic",
    )
    hybrid_version: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )
    semantic_enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=false(),
    )
    semantic_status: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )
    semantic_model_name: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )
    semantic_model_version: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )
    semantic_fallback_reason: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    candidate: Mapped[Candidate] = relationship()
    job: Mapped[Job] = relationship()

    def __repr__(self) -> str:
        return (
            f"<CandidateJobMatch id={self.id!r} candidate_id={self.candidate_id!r} "
            f"job_id={self.job_id!r} score={self.overall_score!r}>"
        )
