from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.enums import CompanyVerificationStatus


class DiscoveredCompanyResponse(BaseModel):
    """Public metadata for an automatically discovered company and career page."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    normalized_name: str
    official_website: str | None
    career_page_url: str | None
    ats_platform: str | None
    ats_board_id: str | None
    discovery_source_url: str | None
    discovery_evidence: str | None
    verification_status: CompanyVerificationStatus
    last_verified_at: datetime | None
    last_error: str | None
    created_at: datetime
    updated_at: datetime


class SearchCapabilitiesResponse(BaseModel):
    """Honest report of active web-search, ATS, scheduler, and semantic capabilities."""

    general_web_search_configured: bool
    search_provider_name: str | None
    search_provider_status: str  # not_configured | available | unavailable
    search_provider_detail: str
    configured_greenhouse_boards: list[str]
    configured_lever_companies: list[str]
    verified_discovered_boards_count: int
    jobicy_enabled: bool
    scheduler_enabled: bool
    schedule_interval_hours: int
    semantic_matching_enabled: bool
