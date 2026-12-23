from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.rate_limit import login_rate_limit, register_rate_limit
from app.core.security import SecurityConfigurationError, create_access_token
from app.db.session import get_db
from app.models import Candidate, User
from app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserResponse
from app.services.auth import AuthError, authenticate_user, register_user

router = APIRouter(tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
    dependencies=[Depends(register_rate_limit)],
)
def register(
    payload: RegisterRequest,
    db: Session = Depends(get_db),
) -> UserResponse:
    """Create a user account using Argon2id password hashing."""
    try:
        user = register_user(db, email=payload.email, password=payload.password)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return UserResponse(
        id=user.id,
        email=user.email,
        is_active=user.is_active,
        candidate_id=None,
        created_at=user.created_at,
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate and issue a signed JWT access token",
    dependencies=[Depends(login_rate_limit)],
)
def login(
    payload: LoginRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Verify credentials and return a signed bearer JWT access token."""
    try:
        user = authenticate_user(db, email=payload.email, password=payload.password)
        token, expires_in = create_access_token(user.id, settings)
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
            headers={"WWW-Authenticate": "Bearer"}
            if exc.status_code == status.HTTP_401_UNAUTHORIZED
            else None,
        ) from exc
    except SecurityConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication service is misconfigured.",
        ) from exc

    return TokenResponse(access_token=token, expires_in=expires_in)


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Return the currently authenticated user account",
)
def get_me(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserResponse:
    """Return safe account metadata for the authenticated bearer token."""
    candidate_id = db.scalar(
        select(Candidate.id).where(Candidate.user_id == current_user.id)
    )
    return UserResponse(
        id=current_user.id,
        email=current_user.email,
        is_active=current_user.is_active,
        candidate_id=candidate_id,
        created_at=current_user.created_at,
    )
