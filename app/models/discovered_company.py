from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    DateTime,
    Enum,
    Index,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin
from app.models.enums import CompanyVerificationStatus


class DiscoveredCompany(TimestampMixin, Base):
    """Company, career page, and optional ATS board discovered from web search."""

    __tablename__ = "discovered_companies"
    __table_args__ = (
        # Deduplicate strictly on verified (ats_platform, ats_board_id) when present.
        Index(
            "uq_discovered_companies_ats_board",
            "ats_platform",
            "ats_board_id",
            unique=True,
        ),
        Index("ix_discovered_companies_norm_name", "normalized_name"),
        Index("ix_discovered_companies_status", "verification_status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(255), nullable=False)
    official_website: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    career_page_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    ats_platform: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ats_board_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    discovery_source_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    discovery_evidence: Mapped[str | None] = mapped_column(Text, nullable=True)
    verification_status: Mapped[CompanyVerificationStatus] = mapped_column(
        Enum(
            CompanyVerificationStatus,
            name="company_verification_status",
            values_callable=lambda e: [m.value for m in e],
            native_enum=False,
            validate_strings=True,
            create_constraint=True,
            length=32,
        ),
        nullable=False,
        default=CompanyVerificationStatus.DISCOVERED,
        server_default=CompanyVerificationStatus.DISCOVERED.value,
    )
    last_verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_error: Mapped[str | None] = mapped_column(String(255), nullable=True)
