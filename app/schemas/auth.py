import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    """Request payload for creating a new user account."""

    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    """Request payload for authenticating an existing user account."""

    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=1, max_length=128)


class TokenResponse(BaseModel):
    """Bearer JWT access token payload."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class UserResponse(BaseModel):
    """Public user account representation (never exposes hashed_password)."""

    id: uuid.UUID
    email: str
    is_active: bool
    candidate_id: uuid.UUID | None = None
    created_at: datetime
