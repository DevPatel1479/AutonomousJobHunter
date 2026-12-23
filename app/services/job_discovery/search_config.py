from __future__ import annotations

from dataclasses import dataclass

from app.services.job_discovery.adapter import DiscoveryQuery


@dataclass(frozen=True)
class DiscoverySearchPreset:
    """Controlled search preset decoupled from source-specific adapters."""

    name: str
    tag: str
    geo: str | None = None


DEFAULT_SEARCH_PRESETS: tuple[DiscoverySearchPreset, ...] = (
    DiscoverySearchPreset(name="Python Developer", tag="python"),
    DiscoverySearchPreset(name="Django Developer", tag="django"),
    DiscoverySearchPreset(name="Flutter Developer", tag="flutter"),
    DiscoverySearchPreset(name="Full Stack Developer", tag="full-stack"),
    DiscoverySearchPreset(name="Backend Developer", tag="backend"),
    DiscoverySearchPreset(name="Software Engineer", tag="software-engineer"),
    DiscoverySearchPreset(name="AI Intern", tag="ai"),
)


def build_discovery_query(
    preset: DiscoverySearchPreset,
    *,
    page_size: int = 50,
    cursor: str | None = None,
    geo_override: str | None = None,
) -> DiscoveryQuery:
    """Convert a search preset into a validated DiscoveryQuery contract."""
    return DiscoveryQuery(
        keywords=preset.tag,
        location=geo_override if geo_override is not None else preset.geo,
        page_size=page_size,
        cursor=cursor,
    )
