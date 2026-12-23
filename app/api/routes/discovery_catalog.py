from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.models import CompanyVerificationStatus, DiscoveredCompany, User
from app.schemas.discovery_catalog import (
    DiscoveredCompanyResponse,
    SearchCapabilitiesResponse,
)
from app.services.job_discovery.source_registry import build_configured_search_providers

router = APIRouter(tags=["Discovery Catalog"])


@router.get(
    "/discovery/capabilities",
    response_model=SearchCapabilitiesResponse,
    status_code=status.HTTP_200_OK,
    summary="Report actual active web-search, ATS, scheduler, and semantic capabilities",
)
async def get_discovery_capabilities(
    check_provider: bool = Query(default=False),
    _current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> SearchCapabilitiesResponse:
    """Explicitly report whether general web search is configured and reachable."""
    providers = build_configured_search_providers(settings)
    if not providers:
        sp_name = None
        sp_status = "not_configured"
        sp_detail = (
            "General web search is unavailable: DISCOVERY_SEARXNG_BASE_URL is not configured. "
            "Only configured ATS boards and optional Jobicy API are active."
        )
    elif check_provider:
        sp_name = providers[0].provider_name
        sp_status, sp_detail = await providers[0].check_health()
    else:
        sp_name = providers[0].provider_name
        sp_status = "configured"
        sp_detail = "SearXNG JSON provider is configured (pass ?check_provider=true to probe connectivity)."

    verified_count = (
        db.scalar(
            select(func.count(DiscoveredCompany.id)).where(
                DiscoveredCompany.verification_status == CompanyVerificationStatus.VERIFIED,
                DiscoveredCompany.ats_board_id.is_not(None),
            )
        )
        or 0
    )

    return SearchCapabilitiesResponse(
        general_web_search_configured=bool(providers),
        search_provider_name=sp_name,
        search_provider_status=sp_status,
        search_provider_detail=sp_detail,
        configured_greenhouse_boards=list(settings.discovery_greenhouse_boards),
        configured_lever_companies=list(settings.discovery_lever_companies),
        verified_discovered_boards_count=int(verified_count),
        jobicy_enabled=settings.discovery_jobicy_enabled,
        scheduler_enabled=settings.discovery_scheduler_enabled,
        schedule_interval_hours=settings.discovery_schedule_interval_hours,
        semantic_matching_enabled=settings.semantic_matching_enabled,
    )


@router.get(
    "/discovery/companies",
    response_model=list[DiscoveredCompanyResponse],
    status_code=status.HTTP_200_OK,
    summary="List automatically discovered companies and career pages",
)
def list_discovered_companies(
    verification_status: CompanyVerificationStatus | None = Query(default=None, alias="status"),
    ats_platform: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DiscoveredCompanyResponse]:
    stmt = select(DiscoveredCompany)
    if verification_status is not None:
        stmt = stmt.where(DiscoveredCompany.verification_status == verification_status)
    if ats_platform is not None:
        stmt = stmt.where(DiscoveredCompany.ats_platform == ats_platform.strip().lower())
    stmt = stmt.order_by(DiscoveredCompany.created_at.desc(), DiscoveredCompany.id.asc()).limit(limit).offset(offset)
    return [DiscoveredCompanyResponse.model_validate(r) for r in db.scalars(stmt).all()]


@router.get(
    "/discovery/ats-boards",
    response_model=list[DiscoveredCompanyResponse],
    status_code=status.HTTP_200_OK,
    summary="List discovered Greenhouse and Lever ATS board identifiers",
)
def list_discovered_ats_boards(
    verified_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DiscoveredCompanyResponse]:
    stmt = select(DiscoveredCompany).where(DiscoveredCompany.ats_board_id.is_not(None))
    if verified_only:
        stmt = stmt.where(DiscoveredCompany.verification_status == CompanyVerificationStatus.VERIFIED)
    stmt = stmt.order_by(DiscoveredCompany.last_verified_at.desc().nulls_last(), DiscoveredCompany.id.asc()).limit(limit).offset(offset)
    return [DiscoveredCompanyResponse.model_validate(r) for r in db.scalars(stmt).all()]
