from __future__ import annotations

import logging
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import httpx

from app.services.job_discovery.adapter import (
    JobSourceError,
    SourceAuthenticationError,
    SourceParseError,
    SourceRateLimitedError,
    SourceTimeoutError,
    SourceUnavailableError,
)
from app.services.job_discovery.http_client import (
    _DEFAULT_CONNECT_TIMEOUT,
    _DEFAULT_MAX_REDIRECTS,
    _DEFAULT_USER_AGENT,
    UnsafeRequestURLError,
    _is_disallowed_ip,
    resolve_and_validate_host,
)

logger = logging.getLogger(__name__)

_MAX_HTML_BYTES = 2 * 1024 * 1024  # 2 MiB hard cap for fetched job pages
_ALLOWED_TEXT_MEDIA_TYPES = frozenset({"text/html", "application/xhtml+xml", "text/plain"})


@dataclass(frozen=True)
class FetchedPage:
    """Safely fetched untrusted job webpage payload."""

    final_url: str
    status_code: int
    content_type: str
    html: str
    redirected_hosts: tuple[str, ...] = ()


def _validate_page_url(url: str, source_name: str, allowed_hosts: frozenset[str] | None) -> tuple[str, int]:
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise UnsafeRequestURLError(source_name, "Job page fetches must use https://.")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeRequestURLError(source_name, "URLs with embedded credentials are rejected.")
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        raise UnsafeRequestURLError(source_name, "URL missing hostname.")
    if hostname in {"localhost"} or hostname.endswith(".local") or hostname.endswith(".internal"):
        raise UnsafeRequestURLError(source_name, "Internal hostnames are disallowed.")
    try:
        if _is_disallowed_ip(hostname):
            raise UnsafeRequestURLError(source_name, "Disallowed IP address target.")
    except ValueError:
        pass
    if allowed_hosts is not None and hostname not in allowed_hosts:
        raise UnsafeRequestURLError(source_name, "Page hostname is not in the configured allowlist.")
    return hostname, parsed.port or 443


async def fetch_job_page(
    url: str,
    *,
    source_name: str = "web_page",
    allowed_hosts: frozenset[str] | None = None,
    max_bytes: int = _MAX_HTML_BYTES,
    max_redirects: int = _DEFAULT_MAX_REDIRECTS,
    timeout_seconds: float = 12.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FetchedPage:
    """Fetch a public HTTPS HTML job page safely with SSRF, redirect, and size guards.

    Never executes JavaScript or downloads binary attachments.
    """
    timeout = httpx.Timeout(
        connect=min(_DEFAULT_CONNECT_TIMEOUT, timeout_seconds),
        read=timeout_seconds,
        write=_DEFAULT_CONNECT_TIMEOUT,
        pool=_DEFAULT_CONNECT_TIMEOUT,
    )
    headers = {
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8",
        "User-Agent": _DEFAULT_USER_AGENT,
    }
    current_url = url
    redirect_hosts: list[str] = []

    async with httpx.AsyncClient(
        verify=True,
        follow_redirects=False,
        timeout=timeout,
        transport=transport,
    ) as client:
        for hop in range(max_redirects + 1):
            host, port = _validate_page_url(current_url, source_name, allowed_hosts)
            if transport is None:
                await resolve_and_validate_host(host, port, source_name=source_name)
            try:
                async with client.stream("GET", current_url, headers=headers) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        if hop >= max_redirects:
                            raise SourceUnavailableError(source_name, "Exceeded maximum redirects.")
                        loc = resp.headers.get("location")
                        if not loc:
                            raise SourceUnavailableError(source_name, "Redirect missing Location header.")
                        next_url = urljoin(str(resp.url), loc)
                        next_host, next_port = _validate_page_url(next_url, source_name, allowed_hosts)
                        if transport is None:
                            await resolve_and_validate_host(next_host, next_port, source_name=source_name)
                        redirect_hosts.append(next_host)
                        current_url = next_url
                        continue

                    if resp.status_code == 429:
                        raise SourceRateLimitedError(source_name, "Page rate limited.")
                    if resp.status_code in {401, 403}:
                        raise SourceAuthenticationError(source_name, f"Access denied ({resp.status_code}).")
                    if resp.status_code >= 500:
                        raise SourceUnavailableError(source_name, f"Server error ({resp.status_code}).")
                    if resp.status_code >= 400:
                        raise JobSourceError(source_name, f"Client error ({resp.status_code}).")

                    media_type = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    if media_type not in _ALLOWED_TEXT_MEDIA_TYPES:
                        raise SourceParseError(
                            source_name,
                            f"Unsupported page content type: {media_type or 'missing'}.",
                        )

                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.aiter_bytes():
                        total += len(chunk)
                        if total > max_bytes:
                            raise SourceParseError(source_name, "Job page exceeded maximum size.")
                        chunks.append(chunk)

                    raw_html = b"".join(chunks).decode("utf-8", errors="replace")
                    return FetchedPage(
                        final_url=str(resp.url),
                        status_code=resp.status_code,
                        content_type=media_type,
                        html=raw_html,
                        redirected_hosts=tuple(redirect_hosts),
                    )
            except JobSourceError:
                raise
            except httpx.TimeoutException as exc:
                raise SourceTimeoutError(source_name, "Job page request timed out.") from exc
            except httpx.HTTPError as exc:
                raise SourceUnavailableError(
                    source_name, f"Page transport error: {type(exc).__name__}"
                ) from exc

    raise SourceUnavailableError(source_name, "Exceeded maximum redirects.")
