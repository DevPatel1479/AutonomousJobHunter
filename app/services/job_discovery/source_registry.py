from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.models import CompanyVerificationStatus, DiscoveredCompany
from app.services.job_discovery.adapter import JobSourceAdapter
from app.services.job_discovery.sources.greenhouse import GreenhouseBoardAdapter
from app.services.job_discovery.sources.jobicy import JobicySourceAdapter
from app.services.job_discovery.sources.lever import LeverPostingsAdapter
from app.services.job_discovery.sources.searxng import SearXNGSearchProvider


def build_configured_adapters(
    settings: Settings | None = None,
    *,
    db: Session | None = None,
    max_discovered_boards: int = 10,
) -> list[JobSourceAdapter]:
    """Assemble configured ATS/API adapters plus verified dynamically discovered boards."""
    cfg = settings or get_settings()
    adapters: list[JobSourceAdapter] = []
    seen: set[tuple[str, str]] = set()

    for board in cfg.discovery_greenhouse_boards:
        cleaned = board.strip().lower()
        if cleaned and ("greenhouse", cleaned) not in seen:
            seen.add(("greenhouse", cleaned))
            adapters.append(GreenhouseBoardAdapter(cleaned))

    for slug in cfg.discovery_lever_companies:
        cleaned = slug.strip().lower()
        if cleaned and ("lever", cleaned) not in seen:
            seen.add(("lever", cleaned))
            adapters.append(LeverPostingsAdapter(cleaned))

    if db is not None:
        discovered = db.scalars(
            select(DiscoveredCompany)
            .where(
                DiscoveredCompany.verification_status == CompanyVerificationStatus.VERIFIED,
                DiscoveredCompany.ats_platform.in_(["greenhouse", "lever"]),
                DiscoveredCompany.ats_board_id.is_not(None),
            )
            .order_by(DiscoveredCompany.last_verified_at.desc())
            .limit(max_discovered_boards)
        ).all()
        for comp in discovered:
            plat = (comp.ats_platform or "").lower()
            bid = (comp.ats_board_id or "").lower()
            if not bid or (plat, bid) in seen:
                continue
            seen.add((plat, bid))
            if plat == "greenhouse":
                adapters.append(GreenhouseBoardAdapter(bid))
            elif plat == "lever":
                adapters.append(LeverPostingsAdapter(bid))

    if cfg.discovery_jobicy_enabled:
        adapters.append(JobicySourceAdapter())

    return adapters


def build_configured_search_providers(
    settings: Settings | None = None,
) -> list[SearXNGSearchProvider]:
    """Return configured internet search providers (empty if no SearXNG URL set)."""
    cfg = settings or get_settings()
    providers: list[SearXNGSearchProvider] = []
    if cfg.discovery_searxng_base_url and cfg.discovery_searxng_base_url.strip():
        providers.append(
            SearXNGSearchProvider(
                cfg.discovery_searxng_base_url,
                language=cfg.discovery_searxng_language,
                categories=cfg.discovery_searxng_categories,
                default_timeout_seconds=cfg.discovery_searxng_timeout_seconds,
            )
        )
    return providers
