from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.security import create_access_token, hash_password
from app.models import Candidate, User

TEST_JWT_SECRET = "test-only-jwt-secret-key-at-least-32-chars-long"


def make_test_settings(**overrides: object) -> Settings:
    """Create isolated Settings with a deterministic test-only JWT secret."""
    defaults: dict[str, object] = {
        "_env_file": None,
        "database_url": "sqlite:///:memory:",
        "upload_dir": "uploads",
        "jwt_secret_key": TEST_JWT_SECRET,
        "jwt_algorithm": "HS256",
        "jwt_access_token_expire_minutes": 30,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def create_user_and_headers(
    db: Session,
    settings: Settings,
    *,
    email: str | None = None,
    password: str = "StrongTestPass!123",
    is_active: bool = True,
) -> tuple[User, dict[str, str]]:
    """Persist a User with a real Argon2id hash and return Bearer JWT headers."""
    user = User(
        email=email or f"user-{uuid.uuid4().hex[:8]}@example.com",
        hashed_password=hash_password(password),
        is_active=is_active,
    )
    db.add(user)
    db.flush()
    token, _ = create_access_token(user.id, settings)
    return user, {"Authorization": f"Bearer {token}"}


def seed_owned_candidate(
    db: Session,
    settings: Settings,
    *,
    full_name: str,
    email: str,
    location: str | None = None,
) -> tuple[User, Candidate, dict[str, str]]:
    """Create a User + linked Candidate profile + Bearer JWT auth headers."""
    user, headers = create_user_and_headers(db, settings, email=f"acct-{email}")
    candidate = Candidate(
        user_id=user.id,
        full_name=full_name,
        email=email,
        location=location,
    )
    db.add(candidate)
    db.flush()
    return user, candidate, headers
