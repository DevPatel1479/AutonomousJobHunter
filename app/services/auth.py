from __future__ import annotations

import logging
import re

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.security import hash_password, normalize_email, verify_password
from app.models import Candidate, User

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
# Precomputed dummy Argon2id hash to reduce login timing differences on unknown emails.
_DUMMY_PASSWORD_HASH = hash_password("dummy-timing-equalization-value")


class AuthError(Exception):
    """Base error for account and candidate lifecycle operations."""

    status_code: int = 400

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class InvalidCredentialsError(AuthError):
    status_code = 401


class EmailAlreadyRegisteredError(AuthError):
    status_code = 409


class CandidateAlreadyExistsError(AuthError):
    status_code = 409


class CandidateEmailConflictError(AuthError):
    status_code = 409


class AuthValidationError(AuthError):
    status_code = 422


class AuthPersistenceError(AuthError):
    status_code = 500


def _validate_email(raw_email: str) -> str:
    email = normalize_email(raw_email)
    if not _EMAIL_RE.match(email):
        raise AuthValidationError("A valid email address is required.")
    return email


def register_user(db: Session, *, email: str, password: str) -> User:
    """Register a new User account with an Argon2id hashed password."""
    normalized_email = _validate_email(email)
    if len(password) < 8:
        raise AuthValidationError("Password must be at least 8 characters long.")

    existing = db.scalar(select(User.id).where(User.email == normalized_email))
    if existing is not None:
        raise EmailAlreadyRegisteredError(
            "An account with this email already exists."
        )

    user = User(
        email=normalized_email,
        hashed_password=hash_password(password),
        is_active=True,
    )
    try:
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    except IntegrityError as exc:
        db.rollback()
        raise EmailAlreadyRegisteredError(
            "An account with this email already exists."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("User registration failed: %s", type(exc).__name__)
        raise AuthPersistenceError("Failed to create account.") from exc


def authenticate_user(db: Session, *, email: str, password: str) -> User:
    """Authenticate email + password returning identical 401 errors on failure."""
    normalized_email = normalize_email(email)
    user = db.scalar(select(User).where(User.email == normalized_email))

    if user is None:
        verify_password(password, _DUMMY_PASSWORD_HASH)
        raise InvalidCredentialsError("Invalid email or password.")

    if not verify_password(password, user.hashed_password) or not user.is_active:
        raise InvalidCredentialsError("Invalid email or password.")

    return user


def create_candidate_for_user(
    db: Session,
    *,
    user: User,
    full_name: str,
    email: str,
    phone: str | None = None,
    location: str | None = None,
    headline: str | None = None,
    linkedin_url: str | None = None,
    github_url: str | None = None,
    portfolio_url: str | None = None,
) -> Candidate:
    """Create the single Candidate profile owned by an authenticated user."""
    clean_name = full_name.strip()
    if not clean_name:
        raise AuthValidationError("Full name must not be empty.")
    normalized_email = _validate_email(email)

    existing_for_user = db.scalar(
        select(Candidate.id).where(Candidate.user_id == user.id)
    )
    if existing_for_user is not None:
        raise CandidateAlreadyExistsError(
            "A candidate profile already exists for this account."
        )

    existing_email = db.scalar(
        select(Candidate.id).where(Candidate.email == normalized_email)
    )
    if existing_email is not None:
        raise CandidateEmailConflictError(
            "A candidate profile with this email already exists."
        )

    candidate = Candidate(
        user_id=user.id,
        full_name=clean_name,
        email=normalized_email,
        phone=phone.strip() if phone else None,
        location=location.strip() if location else None,
        headline=headline.strip() if headline else None,
        linkedin_url=linkedin_url.strip() if linkedin_url else None,
        github_url=github_url.strip() if github_url else None,
        portfolio_url=portfolio_url.strip() if portfolio_url else None,
    )
    try:
        db.add(candidate)
        db.commit()
        db.refresh(candidate)
        return candidate
    except IntegrityError as exc:
        db.rollback()
        # Re-check which unique constraint collided safely.
        if db.scalar(select(Candidate.id).where(Candidate.user_id == user.id)) is not None:
            raise CandidateAlreadyExistsError(
                "A candidate profile already exists for this account."
            ) from exc
        raise CandidateEmailConflictError(
            "A candidate profile with this email already exists."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Candidate creation failed: %s", type(exc).__name__)
        raise AuthPersistenceError("Failed to create candidate profile.") from exc
