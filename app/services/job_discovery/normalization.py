from __future__ import annotations

import html as html_lib
import ipaddress
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from app.models.enums import EmploymentType, WorkMode

_SPACE_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_COMPANY_SUFFIX_RE = re.compile(
    r"(?:,?\s+(?:inc\.?|incorporated|llc|l\.l\.c\.?|ltd\.?|limited|corp\.?|corporation|plc|co\.?|pvt\.?\s*ltd\.?))+$",
    re.IGNORECASE,
)

# Tracking query parameters removed during canonical URL normalization.
_TRACKING_PARAM_EXACT = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "igshid",
        "mc_cid",
        "mc_eid",
        "ref",
        "referrer",
        "source",
        "src",
        "trk",
        "trkinfo",
        "gh_src",
        "lever-source",
        "lever-origin",
        "_ga",
        "_gl",
    }
)
_TRACKING_PARAM_PREFIXES = ("utm_", "mtm_", "pk_")

_CURRENCY_SYMBOLS: dict[str, str] = {
    "$": "USD",
    "us$": "USD",
    "€": "EUR",
    "£": "GBP",
    "₹": "INR",
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "usd": "USD",
    "eur": "EUR",
    "gbp": "GBP",
    "cad": "CAD",
    "aud": "AUD",
}

_WORK_MODE_MAP: dict[str, WorkMode] = {
    "remote": WorkMode.REMOTE,
    "fully remote": WorkMode.REMOTE,
    "work from home": WorkMode.REMOTE,
    "wfh": WorkMode.REMOTE,
    "telecommute": WorkMode.REMOTE,
    "hybrid": WorkMode.HYBRID,
    "partial remote": WorkMode.HYBRID,
    "onsite": WorkMode.ONSITE,
    "on-site": WorkMode.ONSITE,
    "on site": WorkMode.ONSITE,
    "in-office": WorkMode.ONSITE,
    "in office": WorkMode.ONSITE,
    "office": WorkMode.ONSITE,
}

_EMPLOYMENT_TYPE_MAP: dict[str, EmploymentType] = {
    "full_time": EmploymentType.FULL_TIME,
    "full-time": EmploymentType.FULL_TIME,
    "full time": EmploymentType.FULL_TIME,
    "fulltime": EmploymentType.FULL_TIME,
    "permanent": EmploymentType.FULL_TIME,
    "fte": EmploymentType.FULL_TIME,
    "part_time": EmploymentType.PART_TIME,
    "part-time": EmploymentType.PART_TIME,
    "part time": EmploymentType.PART_TIME,
    "parttime": EmploymentType.PART_TIME,
    "contract": EmploymentType.CONTRACT,
    "contractor": EmploymentType.CONTRACT,
    "c2c": EmploymentType.CONTRACT,
    "w2": EmploymentType.CONTRACT,
    "internship": EmploymentType.INTERNSHIP,
    "intern": EmploymentType.INTERNSHIP,
    "freelance": EmploymentType.FREELANCE,
    "freelancer": EmploymentType.FREELANCE,
    "temporary": EmploymentType.TEMPORARY,
    "temp": EmploymentType.TEMPORARY,
    "seasonal": EmploymentType.TEMPORARY,
}


@dataclass(frozen=True)
class NormalizedSalary:
    """Validated structured salary range."""

    salary_min: Decimal | None
    salary_max: Decimal | None
    currency: str | None


def normalize_description(value: str | None, *, max_length: int = 20000) -> str | None:
    """Strip HTML tags/entities and collapse whitespace safely for untrusted text."""
    if not value:
        return None
    unescaped = html_lib.unescape(value)
    no_tags = re.sub(r"<[^>]+>", " ", unescaped)
    cleaned = normalize_whitespace(no_tags)
    if not cleaned:
        return None
    return cleaned[:max_length]


def normalize_whitespace(value: str | None) -> str | None:
    """Normalize Unicode compatibility forms, zero-width chars, and repeated spaces."""
    if value is None:
        return None
    cleaned = unicodedata.normalize("NFKC", value)
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    return cleaned or None


def normalize_title(value: str) -> str:
    """Normalize whitespace in a job title while preserving display casing/levels."""
    normalized = normalize_whitespace(value)
    if not normalized:
        raise ValueError("Job title must not be empty.")
    return normalized


def normalize_company_name(value: str | None) -> str | None:
    """Normalize whitespace in a company name while preserving its display suffix."""
    return normalize_whitespace(value)


def canonical_company_key(value: str | None) -> str:
    """Build a lowercase legal-suffix-stripped company key for comparison only."""
    cleaned = normalize_whitespace(value)
    if not cleaned:
        return ""
    stripped = _COMPANY_SUFFIX_RE.sub("", cleaned).strip(" ,.-")
    return stripped.lower()


def normalize_location(value: str | None) -> str | None:
    """Normalize whitespace and comma spacing in a location string."""
    cleaned = normalize_whitespace(value)
    if not cleaned:
        return None
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    return cleaned.strip(" ,") or None


def normalize_work_mode(raw: str | None) -> WorkMode:
    """Map source-specific work-mode strings conservatively to WorkMode."""
    cleaned = normalize_whitespace(raw)
    if not cleaned:
        return WorkMode.UNKNOWN
    lowered = cleaned.lower()
    if lowered in _WORK_MODE_MAP:
        return _WORK_MODE_MAP[lowered]
    if "hybrid" in lowered:
        return WorkMode.HYBRID
    if "remote" in lowered or "wfh" in lowered:
        return WorkMode.REMOTE
    if "on-site" in lowered or "onsite" in lowered or "on site" in lowered:
        return WorkMode.ONSITE
    return WorkMode.UNKNOWN


def normalize_employment_type(raw: str | None) -> EmploymentType:
    """Map source-specific employment-type strings conservatively to EmploymentType."""
    cleaned = normalize_whitespace(raw)
    if not cleaned:
        return EmploymentType.UNKNOWN
    lowered = cleaned.lower()
    if lowered in _EMPLOYMENT_TYPE_MAP:
        return _EMPLOYMENT_TYPE_MAP[lowered]
    return EmploymentType.UNKNOWN


def normalize_skills(
    skills: Iterable[str] | None,
    *,
    max_skills: int = 100,
    max_skill_len: int = 80,
) -> list[str]:
    """Normalize, bound, and case-insensitively deduplicate skill tags."""
    if not skills:
        return []
    result: list[str] = []
    seen: set[str] = set()
    for raw in skills:
        item = normalize_whitespace(raw)
        if not item or len(item) > max_skill_len:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
        if len(result) >= max_skills:
            break
    return result


def _is_tracking_param(name: str) -> bool:
    lowered = name.lower()
    return lowered in _TRACKING_PARAM_EXACT or lowered.startswith(
        _TRACKING_PARAM_PREFIXES
    )


def _is_disallowed_ip_literal(hostname: str) -> bool:
    """Reject loopback/private/link-local IP literals as basic SSRF hygiene."""
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved


def normalize_url(raw_url: str | None) -> str | None:
    """Canonicalize an HTTP/HTTPS job URL while preserving meaningful query params.

    - Rejects non-HTTP(S) schemes, embedded credentials, and private/loopback IP literals.
    - Lowercases scheme and hostname, drops default ports (:80, :443) and fragments.
    - Removes known tracking query parameters and sorts remaining parameters.
    - Normalizes trailing slash (except root path).
    """
    cleaned = normalize_whitespace(raw_url)
    if not cleaned:
        return None

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError("Job URL must use http:// or https:// scheme.")
    if not parsed.hostname:
        raise ValueError("Job URL must include a valid hostname.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Job URL must not contain embedded credentials.")

    host = parsed.hostname.lower()
    if host == "localhost" or _is_disallowed_ip_literal(host):
        raise ValueError("Job URL must not target localhost or private IP addresses.")

    port = parsed.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    netloc = f"{host}:{port}" if port is not None else host

    path = parsed.path or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not _is_tracking_param(k)
    ]
    kept_params.sort(key=lambda item: (item[0].lower(), item[1]))
    query = urlencode(kept_params)

    canonical = urlunparse((scheme, netloc, path, "", query, ""))
    if len(canonical) > 1024:
        raise ValueError("Normalized URL exceeds maximum allowed length (1024).")
    return canonical


def _to_decimal(value: Decimal | int | float | str | None) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, float)):
        dec = Decimal(str(value))
    elif isinstance(value, str):
        cleaned = normalize_whitespace(value)
        if not cleaned:
            return None
        cleaned = cleaned.replace(",", "")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError("Invalid numeric salary value.") from exc
    else:
        raise ValueError("Unsupported salary value type.")

    if not dec.is_finite():
        raise ValueError("Salary value must be finite.")
    if dec < 0:
        raise ValueError("Salary value must not be negative.")
    return dec.quantize(Decimal("0.01"))


def normalize_currency(raw_currency: str | None) -> str | None:
    """Normalize a currency symbol or ISO code into a 3-letter uppercase code."""
    cleaned = normalize_whitespace(raw_currency)
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered in _CURRENCY_SYMBOLS:
        return _CURRENCY_SYMBOLS[lowered]
    upper = cleaned.upper()
    if len(upper) == 3 and upper.isalpha():
        return upper
    raise ValueError("Unsupported or invalid salary currency code.")


def normalize_salary(
    salary_min: Decimal | int | float | str | None = None,
    salary_max: Decimal | int | float | str | None = None,
    currency: str | None = None,
) -> NormalizedSalary:
    """Validate and normalize structured salary bounds and currency."""
    min_val = _to_decimal(salary_min)
    max_val = _to_decimal(salary_max)
    curr = normalize_currency(currency)

    if min_val is not None and max_val is not None and min_val > max_val:
        raise ValueError("salary_min cannot exceed salary_max.")

    return NormalizedSalary(
        salary_min=min_val,
        salary_max=max_val,
        currency=curr,
    )
