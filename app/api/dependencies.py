import uuid

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import (
    InvalidTokenError,
    SecurityConfigurationError,
    decode_access_token,
)
from app.db.session import get_db
from app.models import (
    ApplicationAnswer,
    Candidate,
    CandidateMemory,
    ResumeVersion,
    User,
)

_bearer_scheme = HTTPBearer(auto_error=False)
_BEARER_HEADERS = {"WWW-Authenticate": "Bearer"}


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """Authenticate the caller via signed Bearer JWT and return the active User."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers=_BEARER_HEADERS,
        )

    try:
        user_id = decode_access_token(credentials.credentials, settings)
    except SecurityConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication service is misconfigured.",
        ) from exc
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers=_BEARER_HEADERS,
        ) from exc

    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers=_BEARER_HEADERS,
        )

    return user


def require_owned_candidate(
    db: Session,
    candidate_id: uuid.UUID,
    current_user: User,
) -> Candidate:
    """Ensure candidate exists (404) and is owned by current_user (403)."""
    candidate = db.get(Candidate, candidate_id)
    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Candidate not found.",
        )
    if candidate.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied.",
        )
    return candidate


def require_owned_resume_version(
    db: Session,
    resume_version_id: uuid.UUID,
    current_user: User,
) -> ResumeVersion:
    """Ensure resume version exists (404) and its candidate belongs to current_user (403)."""
    row = db.execute(
        select(ResumeVersion, Candidate.user_id)
        .join(Candidate, ResumeVersion.candidate_id == Candidate.id)
        .where(ResumeVersion.id == resume_version_id)
    ).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Resume version not found.",
        )
    resume_version, owner_user_id = row
    if owner_user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied.",
        )
    return resume_version


def require_owned_memory(
    db: Session,
    memory_id: uuid.UUID,
    current_user: User,
    *,
    expected_candidate_id: uuid.UUID | None = None,
) -> CandidateMemory:
    """Ensure memory exists (404) and is owned by current_user (403)."""
    row = db.execute(
        select(CandidateMemory, Candidate.user_id)
        .join(Candidate, CandidateMemory.candidate_id == Candidate.id)
        .where(CandidateMemory.id == memory_id)
    ).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Candidate memory not found.",
        )
    memory, owner_user_id = row
    if owner_user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied.",
        )
    if (
        expected_candidate_id is not None
        and memory.candidate_id != expected_candidate_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Candidate memory not found.",
        )
    return memory


def require_owned_answer(
    db: Session,
    answer_id: uuid.UUID,
    current_user: User,
) -> ApplicationAnswer:
    """Ensure application answer exists (404) and is owned by current_user (403)."""
    row = db.execute(
        select(ApplicationAnswer, Candidate.user_id)
        .join(Candidate, ApplicationAnswer.candidate_id == Candidate.id)
        .where(ApplicationAnswer.id == answer_id)
    ).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Application answer not found.",
        )
    answer, owner_user_id = row
    if owner_user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied.",
        )
    return answer
