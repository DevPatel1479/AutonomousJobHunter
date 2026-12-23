from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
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

logger = logging.getLogger(__name__)

_DEFAULT_MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MiB
_DEFAULT_MAX_REDIRECTS = 3
_DEFAULT_CONNECT_TIMEOUT = 5.0
_DEFAULT_READ_TIMEOUT = 15.0
_DEFAULT_USER_AGENT = "AutonomousJobHunter/0.1 (permitted-public-api-client)"


class UnsafeRequestURLError(JobSourceError):
    """Raised when an outbound request URL fails allowlist or SSRF validation."""


@dataclass(frozen=True)
class SecureJSONResponse:
    """Validated JSON response returned by SecureAsyncHTTPClient."""

    url: str
    status_code: int
    content_type: str
    data: Any = None


def _is_disallowed_ip(raw_ip: str) -> bool:
    ip = ipaddress.ip_address(raw_ip)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_outbound_url(
    url: str,
    *,
    source_name: str,
    allowed_hosts: frozenset[str],
) -> tuple[str, int]:
    """Validate HTTPS scheme, absence of credentials, and strict host allowlist."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme != "https":
        raise UnsafeRequestURLError(
            source_name,
            "Outbound job-source requests must use https://.",
        )
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeRequestURLError(
            source_name,
            "Outbound job-source URLs must not contain embedded credentials.",
        )
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname or hostname not in allowed_hosts:
        raise UnsafeRequestURLError(
            source_name,
            "Outbound job-source hostname is not in the configured allowlist.",
        )
    port = parsed.port or 443
    return hostname, port


async def resolve_and_validate_host(
    hostname: str,
    port: int,
    *,
    source_name: str,
) -> list[str]:
    """Resolve hostname asynchronously and reject any private/reserved IP address."""
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        if _is_disallowed_ip(hostname):
            raise UnsafeRequestURLError(
                source_name,
                "Outbound target IP address is disallowed.",
            )
        return [hostname]

    try:
        addr_infos = await asyncio.to_thread(
            socket.getaddrinfo,
            hostname,
            port,
            type=socket.SOCK_STREAM,
        )
    except OSError as exc:
        raise SourceUnavailableError(
            source_name,
            f"DNS resolution failed: {type(exc).__name__}",
        ) from exc

    resolved_ips: list[str] = []
    for info in addr_infos:
        sockaddr = info[4]
        raw_ip = str(sockaddr[0])
        if _is_disallowed_ip(raw_ip):
            raise UnsafeRequestURLError(
                source_name,
                "Outbound target resolved to a disallowed IP address.",
            )
        if raw_ip not in resolved_ips:
            resolved_ips.append(raw_ip)

    if not resolved_ips:
        raise SourceUnavailableError(source_name, "Hostname returned no IP addresses.")

    return resolved_ips


def _parse_retry_after(header_value: str | None) -> int | None:
    if not header_value:
        return None
    stripped = header_value.strip()
    return int(stripped) if stripped.isdigit() else None


class SecureAsyncHTTPClient:
    """Bounded, TLS-verified async HTTP client with host allowlist and SSRF checks.

    Residual limitation: httpx re-resolves the hostname inside its TCP connector
    after `resolve_and_validate_host()` runs. Full zero-window DNS-rebinding
    immunity requires a custom socket connector pinning the validated IP with
    TLS SNI (`sni_hostname`), or an egress-filtering proxy at deployment time.
    """

    def __init__(
        self,
        *,
        source_name: str,
        allowed_hosts: frozenset[str],
        connect_timeout: float = _DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = _DEFAULT_READ_TIMEOUT,
        max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES,
        max_redirects: int = _DEFAULT_MAX_REDIRECTS,
        user_agent: str = _DEFAULT_USER_AGENT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.source_name = source_name
        self.allowed_hosts = frozenset(h.lower().rstrip(".") for h in allowed_hosts)
        self.max_response_bytes = max_response_bytes
        self.max_redirects = max_redirects
        self.user_agent = user_agent
        self._timeout = httpx.Timeout(
            connect=connect_timeout,
            read=read_timeout,
            write=connect_timeout,
            pool=connect_timeout,
        )
        self._transport = transport

    async def get_json(
        self,
        url: str,
        *,
        params: Mapping[str, str | int] | None = None,
        timeout_seconds: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> SecureJSONResponse:
        """Perform a validated GET request returning decoded JSON."""
        request_timeout = (
            httpx.Timeout(
                connect=min(_DEFAULT_CONNECT_TIMEOUT, timeout_seconds),
                read=timeout_seconds,
                write=min(_DEFAULT_CONNECT_TIMEOUT, timeout_seconds),
                pool=min(_DEFAULT_CONNECT_TIMEOUT, timeout_seconds),
            )
            if timeout_seconds is not None
            else self._timeout
        )

        req_headers = {
            "Accept": "application/json",
            "User-Agent": self.user_agent,
        }
        if headers:
            req_headers.update(headers)

        current_url = url
        current_params = params

        async with httpx.AsyncClient(
            verify=True,  # Always verify TLS certificates.
            follow_redirects=False,  # Validate every redirect hop manually.
            timeout=request_timeout,
            transport=self._transport,
        ) as client:
            for redirect_count in range(self.max_redirects + 1):
                hostname, port = validate_outbound_url(
                    current_url,
                    source_name=self.source_name,
                    allowed_hosts=self.allowed_hosts,
                )
                # Skip DNS lookup only when a mock transport is injected for unit tests.
                if self._transport is None:
                    await resolve_and_validate_host(
                        hostname,
                        port,
                        source_name=self.source_name,
                    )

                try:
                    async with client.stream(
                        "GET",
                        current_url,
                        params=current_params,
                        headers=req_headers,
                    ) as response:
                        # Manual redirect validation
                        if response.status_code in {301, 302, 303, 307, 308}:
                            if redirect_count >= self.max_redirects:
                                raise SourceUnavailableError(
                                    self.source_name,
                                    "Exceeded maximum allowed redirects.",
                                )
                            location = response.headers.get("location")
                            if not location:
                                raise SourceUnavailableError(
                                    self.source_name,
                                    "Redirect response missing Location header.",
                                )
                            next_url = urljoin(str(response.url), location)
                            # Re-validate destination host & scheme before following.
                            next_host, next_port = validate_outbound_url(
                                next_url,
                                source_name=self.source_name,
                                allowed_hosts=self.allowed_hosts,
                            )
                            if self._transport is None:
                                await resolve_and_validate_host(
                                    next_host,
                                    next_port,
                                    source_name=self.source_name,
                                )
                            current_url = next_url
                            current_params = None
                            continue

                        if response.status_code == 429:
                            retry_after = _parse_retry_after(
                                response.headers.get("retry-after")
                            )
                            msg = "Source rate limit exceeded."
                            if retry_after is not None:
                                msg = f"Source rate limit exceeded (retry after {retry_after}s)."
                            raise SourceRateLimitedError(self.source_name, msg)

                        if response.status_code in {401, 403}:
                            raise SourceAuthenticationError(
                                self.source_name,
                                f"Source rejected request ({response.status_code}).",
                            )

                        if response.status_code >= 500:
                            raise SourceUnavailableError(
                                self.source_name,
                                f"Source returned server error ({response.status_code}).",
                            )

                        if response.status_code >= 400:
                            raise JobSourceError(
                                self.source_name,
                                f"Source returned client error ({response.status_code}).",
                            )

                        raw_ct = response.headers.get("content-type", "")
                        media_type = raw_ct.split(";", 1)[0].strip().lower()
                        if media_type not in {"application/json", "text/json"}:
                            raise SourceParseError(
                                self.source_name,
                                f"Unexpected response content type: {media_type or 'missing'}.",
                            )

                        # Stream body with strict byte ceiling.
                        declared_len = response.headers.get("content-length")
                        if (
                            declared_len
                            and declared_len.isdigit()
                            and int(declared_len) > self.max_response_bytes
                        ):
                            raise SourceParseError(
                                self.source_name,
                                "Source response exceeded maximum allowed size.",
                            )

                        chunks: list[bytes] = []
                        total = 0
                        async for chunk in response.aiter_bytes():
                            total += len(chunk)
                            if total > self.max_response_bytes:
                                raise SourceParseError(
                                    self.source_name,
                                    "Source response exceeded maximum allowed size.",
                                )
                            chunks.append(chunk)

                        body_bytes = b"".join(chunks)
                        import json

                        try:
                            parsed_data = json.loads(body_bytes.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                            raise SourceParseError(
                                self.source_name,
                                "Source returned malformed JSON.",
                            ) from exc

                        return SecureJSONResponse(
                            url=str(response.url),
                            status_code=response.status_code,
                            content_type=media_type,
                            data=parsed_data,
                        )
                except JobSourceError:
                    raise
                except httpx.TimeoutException as exc:
                    raise SourceTimeoutError(
                        self.source_name,
                        "Source request timed out.",
                    ) from exc
                except httpx.HTTPError as exc:
                    logger.warning(
                        "HTTP error fetching source=%s type=%s",
                        self.source_name,
                        type(exc).__name__,
                    )
                    raise SourceUnavailableError(
                        self.source_name,
                        f"Source transport failure: {type(exc).__name__}",
                    ) from exc

        raise SourceUnavailableError(
            self.source_name,
            "Exceeded maximum allowed redirects.",
        )
