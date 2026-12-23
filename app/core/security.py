from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import jwt
from pwdlib import PasswordHash

from app.core.config import Settings

_password_hasher = PasswordHash.recommended()
_MIN_SECRET_LENGTH = 32
_ALLOWED_ALGORITHMS = frozenset({"HS256", "HS384", "HS512"})
_ACCESS_TOKEN_TYPE = "access"


class SecurityConfigurationError(RuntimeError):
    """Raised when JWT security settings are missing or unsafe."""


class InvalidTokenError(Exception):
    """Raised when a bearer token is invalid, expired, or has wrong claims."""


_PLACEHOLDER_PREFIX = "REPLACE_WITH_"


def _get_signing_key(settings: Settings) -> tuple[str, str]:
    secret = settings.jwt_secret_key
    if (
        not secret
        or len(secret.strip()) < _MIN_SECRET_LENGTH
        or secret.strip().startswith(_PLACEHOLDER_PREFIX)
    ):
        raise SecurityConfigurationError(
            "JWT_SECRET_KEY must be configured with at least 32 characters."
        )
    algorithm = settings.jwt_algorithm.strip().upper()
    if algorithm not in _ALLOWED_ALGORITHMS:
        raise SecurityConfigurationError("Unsupported JWT signing algorithm.")
    return secret, algorithm


def normalize_email(email: str) -> str:
    """Normalize account/candidate email addresses consistently."""
    return email.strip().lower()


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored Argon2id hash."""
    try:
        return _password_hasher.verify(plain_password, hashed_password)
    except Exception:
        return False


def create_access_token(
    user_id: uuid.UUID,
    settings: Settings,
    *,
    expires_delta: timedelta | None = None,
) -> tuple[str, int]:
    """Mint a signed JWT access token and return (token, expires_in_seconds)."""
    secret, algorithm = _get_signing_key(settings)
    now = datetime.now(timezone.utc)
    delta = (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=settings.jwt_access_token_expire_minutes)
    )
    expire_at = now + delta

    payload = {
        "sub": str(user_id),
        "type": _ACCESS_TOKEN_TYPE,
        "iat": int(now.timestamp()),
        "exp": int(expire_at.timestamp()),
    }
    token = jwt.encode(payload, secret, algorithm=algorithm)
    return token, max(1, int(delta.total_seconds()))


def decode_access_token(token: str, settings: Settings) -> uuid.UUID:
    """Validate and decode a signed JWT access token into the subject user UUID."""
    secret, algorithm = _get_signing_key(settings)

    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[algorithm],
            options={"require": ["sub", "exp", "iat", "type"]},
        )
    except jwt.PyJWTError as exc:
        raise InvalidTokenError("Invalid or expired access token.") from exc

    if payload.get("type") != _ACCESS_TOKEN_TYPE:
        raise InvalidTokenError("Invalid token type.")

    raw_sub = payload.get("sub")
    if not isinstance(raw_sub, str):
        raise InvalidTokenError("Invalid token subject.")

    try:
        return uuid.UUID(raw_sub)
    except ValueError as exc:
        raise InvalidTokenError("Invalid token subject.") from exc
