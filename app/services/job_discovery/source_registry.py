from __future__ import annotations

from app.core.config import Settings, get_settings
from app.services.job_discovery.adapter import JobSourceAdapter
from app.services.job_discovery.sources.greenhouse import GreenhouseBoardAdapter
from app.services.job_discovery.sources.jobicy import JobicySourceAdapter
from app.services.job_discovery.sources.lever import LeverPostingsAdapter
from app.services.job_discovery.sources.searxng import SearXNGSearchProvider


def build_configured_adapters(settings: Settings | None = None) -> list[JobSourceAdapter]:
    """Assemble enabled, permitted, no-API-key job source adapters from Settings.

    Jobicy is one optional source alongside public Greenhouse and Lever boards.
    """
    cfg = settings or get_settings()
    adapters: list[JobSourceAdapter] = []

    for board in cfg.discovery_greenhouse_boards:
        cleaned = board.strip()
        if cleaned:
            adapters.append(GreenhouseBoardAdapter(cleaned))

    for slug in cfg.discovery_lever_companies:
        cleaned = slug.strip()
        if cleaned:
            adapters.append(LeverPostingsAdapter(cleaned))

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
        providers.append(SearXNGSearchProvider(cfg.discovery_searxng_base_url))
    return providers
