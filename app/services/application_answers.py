from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
import uuid
from dataclasses import dataclass

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import ApplicationAnswer, ApprovalStatus, Candidate
from app.schemas.answer import AnswerCategory

logger = logging.getLogger(__name__)

_JOB_SCOPE_MARKER = "@job:"
_MAX_CATEGORY_COL_LEN = 100
_MAX_QUESTION_KEY_LEN = 150
_SPACE_RE = re.compile(r"\s+")
_KEY_SLUG_RE = re.compile(r"[^a-z0-9]+")
_CONTEXT_SLUG_RE = re.compile(r"[^a-z0-9._-]+")

_SENSITIVE_CATEGORIES: frozenset[AnswerCategory] = frozenset(
    {
        AnswerCategory.ELIGIBILITY_WORK_AUTHORIZATION,
        AnswerCategory.CURRENT_COMPENSATION,
        AnswerCategory.EXPECTED_COMPENSATION,
    }
)

_SENSITIVE_QUESTION_KEYWORDS: tuple[str, ...] = (
    "work authorization",
    "authorized to work",
    "legally authorized",
    "visa",
    "sponsorship",
    "require sponsorship",
    "citizenship",
    "permanent resident",
    "security clearance",
    "background check",
    "criminal record",
    "convicted",
    "disability",
    "veteran",
    "salary",
    "compensation",
)

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "can",
        "do",
        "for",
        "have",
        "in",
        "is",
        "of",
        "on",
        "or",
        "please",
        "tell",
        "the",
        "this",
        "to",
        "us",
        "what",
        "when",
        "where",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)


class ApplicationAnswerError(Exception):
    """Base error for ApplicationAnswer service operations."""

    status_code: int = 400

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class AnswerCandidateNotFoundError(ApplicationAnswerError):
    status_code = 404


class AnswerNotFoundError(ApplicationAnswerError):
    status_code = 404


class DuplicateAnswerError(ApplicationAnswerError):
    status_code = 409


class InvalidAnswerTransitionError(ApplicationAnswerError):
    status_code = 409


class AnswerValidationError(ApplicationAnswerError):
    status_code = 422


class AnswerPersistenceError(ApplicationAnswerError):
    status_code = 500


@dataclass(frozen=True)
class AnswerView:
    """Rich immutable view over an ApplicationAnswer ORM record."""

    record: ApplicationAnswer
    normalized_question_key: str
    category: AnswerCategory
    is_job_specific: bool
    job_context: str | None
    is_sensitive: bool
    superseded_answer_id: uuid.UUID | None = None


@dataclass(frozen=True)
class AnswerSearchHit:
    """Ranked search match returned by search_candidate_answers."""

    match_score: float
    is_reusable: bool
    answer: AnswerView


def normalize_question_key(question: str) -> str:
    """Build a deterministic canonical key for equivalent question texts."""
    cleaned = unicodedata.normalize("NFKC", question).lower().strip()
    slug = _KEY_SLUG_RE.sub("_", cleaned).strip("_")
    if not slug:
        raise AnswerValidationError("Question must contain alphanumeric characters.")

    if len(slug) <= _MAX_QUESTION_KEY_LEN:
        return slug

    digest = hashlib.sha256(slug.encode("utf-8")).hexdigest()[:10]
    prefix_len = _MAX_QUESTION_KEY_LEN - len(digest) - 1
    return f"{slug[:prefix_len].rstrip('_')}_{digest}"


def _normalize_job_context(job_context: str | None) -> str | None:
    if job_context is None:
        return None
    cleaned = _CONTEXT_SLUG_RE.sub("-", job_context.strip().lower()).strip("-")
    if not cleaned:
        return None
    max_ctx_len = _MAX_CATEGORY_COL_LEN - 45  # leaves room for longest category + marker
    if len(cleaned) > max_ctx_len:
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:8]
        cleaned = f"{cleaned[: max_ctx_len - 9].rstrip('-')}-{digest}"
    return cleaned


def _encode_category(
    category: AnswerCategory,
    job_context: str | None,
) -> tuple[str, str | None]:
    """Encode category and optional job scope into the existing category column.

    General categories contain no `@`, so `@job:<slug>` strictly isolates
    job-specific answers without modifying the existing database schema.
    """
    normalized_ctx = _normalize_job_context(job_context)
    if category is AnswerCategory.JOB_SPECIFIC_MOTIVATION and normalized_ctx is None:
        raise AnswerValidationError(
            "Job-specific motivation answers require a job_context identifier."
        )

    if normalized_ctx is None:
        return category.value, None

    encoded = f"{category.value}{_JOB_SCOPE_MARKER}{normalized_ctx}"
    if len(encoded) > _MAX_CATEGORY_COL_LEN:
        raise AnswerValidationError("Encoded category and job_context exceed limit.")
    return encoded, normalized_ctx


def _decode_category(raw_category: str | None) -> tuple[AnswerCategory, str | None]:
    if not raw_category:
        return AnswerCategory.CUSTOM_QUESTIONS, None

    if _JOB_SCOPE_MARKER in raw_category:
        cat_part, _, ctx_part = raw_category.partition(_JOB_SCOPE_MARKER)
        job_context = ctx_part or None
    else:
        cat_part = raw_category
        job_context = None

    try:
        category = AnswerCategory(cat_part)
    except ValueError:
        category = AnswerCategory.CUSTOM_QUESTIONS

    return category, job_context


def is_sensitive_answer(question: str, category: AnswerCategory) -> bool:
    """Return True for legally significant or sensitive application declarations."""
    if category in _SENSITIVE_CATEGORIES:
        return True
    lowered = _SPACE_RE.sub(" ", question).strip().lower()
    return any(keyword in lowered for keyword in _SENSITIVE_QUESTION_KEYWORDS)


def _to_view(
    record: ApplicationAnswer,
    *,
    superseded_answer_id: uuid.UUID | None = None,
) -> AnswerView:
    category, job_context = _decode_category(record.category)
    is_job_specific = (
        job_context is not None or category is AnswerCategory.JOB_SPECIFIC_MOTIVATION
    )
    return AnswerView(
        record=record,
        normalized_question_key=normalize_question_key(record.question),
        category=category,
        is_job_specific=is_job_specific,
        job_context=job_context,
        is_sensitive=is_sensitive_answer(record.question, category),
        superseded_answer_id=superseded_answer_id,
    )


def _clean_text(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise AnswerValidationError(f"{field_name} must not be empty.")
    return cleaned


def _get_owned_answer(
    db: Session,
    answer_id: uuid.UUID,
    candidate_id: uuid.UUID,
) -> ApplicationAnswer:
    """Fetch an answer verifying ownership without leaking other candidates' rows."""
    record = db.get(ApplicationAnswer, answer_id)
    if record is None or record.candidate_id != candidate_id:
        raise AnswerNotFoundError("Application answer not found.")
    return record


def _check_duplicate_active_answer(
    db: Session,
    *,
    candidate_id: uuid.UUID,
    normalized_key: str,
    job_context: str | None,
    exclude_answer_id: uuid.UUID | None = None,
) -> None:
    existing_rows = db.scalars(
        select(ApplicationAnswer).where(
            ApplicationAnswer.candidate_id == candidate_id,
            ApplicationAnswer.approval_status.in_(
                [ApprovalStatus.PENDING, ApprovalStatus.APPROVED]
            ),
        )
    ).all()

    for row in existing_rows:
        if exclude_answer_id is not None and row.id == exclude_answer_id:
            continue
        _, existing_ctx = _decode_category(row.category)
        if existing_ctx != job_context:
            continue
        if normalize_question_key(row.question) == normalized_key:
            raise DuplicateAnswerError(
                "An active answer already exists for this equivalent question and scope."
            )


def create_application_answer(
    db: Session,
    *,
    candidate_id: uuid.UUID,
    question: str,
    answer: str,
    category: AnswerCategory = AnswerCategory.CUSTOM_QUESTIONS,
    job_context: str | None = None,
) -> AnswerView:
    """Create a new pending ApplicationAnswer after validating uniqueness and scope."""
    if db.get(Candidate, candidate_id) is None:
        raise AnswerCandidateNotFoundError("Candidate not found.")

    clean_question = _clean_text(question, "Question")
    clean_answer = _clean_text(answer, "Answer")
    normalized_key = normalize_question_key(clean_question)
    encoded_category, normalized_ctx = _encode_category(category, job_context)

    _check_duplicate_active_answer(
        db,
        candidate_id=candidate_id,
        normalized_key=normalized_key,
        job_context=normalized_ctx,
    )

    record = ApplicationAnswer(
        candidate_id=candidate_id,
        question=clean_question,
        answer=clean_answer,
        category=encoded_category,
        approval_status=ApprovalStatus.PENDING,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to create application answer: %s", type(exc).__name__)
        raise AnswerPersistenceError("Failed to save application answer.") from exc

    return _to_view(record)


def list_candidate_answers(
    db: Session,
    candidate_id: uuid.UUID,
    *,
    category: AnswerCategory | None = None,
    approval_status: ApprovalStatus | None = None,
    include_job_specific: bool = True,
    job_context: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[AnswerView]:
    """List answers for an existing candidate with optional filters and pagination."""
    if db.get(Candidate, candidate_id) is None:
        raise AnswerCandidateNotFoundError("Candidate not found.")

    normalized_ctx = _normalize_job_context(job_context)

    stmt = (
        select(ApplicationAnswer)
        .where(ApplicationAnswer.candidate_id == candidate_id)
        .order_by(
            ApplicationAnswer.updated_at.desc(),
            ApplicationAnswer.created_at.desc(),
            ApplicationAnswer.id.asc(),
        )
    )
    if approval_status is not None:
        stmt = stmt.where(ApplicationAnswer.approval_status == approval_status)

    views = [_to_view(row) for row in db.scalars(stmt).all()]

    filtered: list[AnswerView] = []
    for view in views:
        if category is not None and view.category is not category:
            continue
        if normalized_ctx is not None:
            if view.is_job_specific and view.job_context != normalized_ctx:
                continue
        elif not include_job_specific and view.is_job_specific:
            continue
        filtered.append(view)

    return filtered[offset : offset + limit]


def _tokenize_question(text: str) -> set[str]:
    key = normalize_question_key(text)
    tokens = [tok for tok in key.split("_") if len(tok) >= 2 and tok not in _STOP_WORDS]
    return set(tokens) if tokens else set(key.split("_"))


def search_candidate_answers(
    db: Session,
    candidate_id: uuid.UUID,
    *,
    question: str | None = None,
    category: AnswerCategory | None = None,
    job_context: str | None = None,
    reusable_only: bool = True,
) -> list[AnswerSearchHit]:
    """Search candidate answers safely by question text and/or category.

    When `reusable_only=True` (default):
    - Only APPROVED answers are returned.
    - Job-specific answers are NEVER returned unless `job_context` matches exactly.
    """
    if db.get(Candidate, candidate_id) is None:
        raise AnswerCandidateNotFoundError("Candidate not found.")

    if question is None and category is None:
        raise AnswerValidationError(
            "Provide at least a question or category to search answers."
        )

    normalized_ctx = _normalize_job_context(job_context)
    query_key = normalize_question_key(question) if question else None
    query_tokens = _tokenize_question(question) if question else set()

    stmt = select(ApplicationAnswer).where(
        ApplicationAnswer.candidate_id == candidate_id
    )
    if reusable_only:
        stmt = stmt.where(ApplicationAnswer.approval_status == ApprovalStatus.APPROVED)

    hits: list[AnswerSearchHit] = []
    for row in db.scalars(stmt).all():
        view = _to_view(row)

        # Strict isolation: job-specific answers never leak into unrelated contexts.
        if view.is_job_specific:
            if normalized_ctx is None or view.job_context != normalized_ctx:
                continue

        if category is not None and view.category is not category:
            continue

        if query_key is not None:
            if view.normalized_question_key == query_key:
                score = 1.0
            else:
                candidate_tokens = _tokenize_question(view.record.question)
                overlap = len(query_tokens & candidate_tokens)
                union = len(query_tokens | candidate_tokens) or 1
                score = round(overlap / union, 4)
                if score == 0.0:
                    continue
        else:
            score = 1.0

        is_reusable = (
            view.record.approval_status is ApprovalStatus.APPROVED
            and (
                not view.is_job_specific
                or (normalized_ctx is not None and view.job_context == normalized_ctx)
            )
        )
        hits.append(AnswerSearchHit(match_score=score, is_reusable=is_reusable, answer=view))

    hits.sort(key=lambda h: (h.match_score, h.answer.record.updated_at), reverse=True)
    return hits


def update_application_answer(
    db: Session,
    *,
    answer_id: uuid.UUID,
    candidate_id: uuid.UUID,
    answer: str,
    question: str | None = None,
    category: AnswerCategory | None = None,
    job_context: str | None = None,
) -> AnswerView:
    """Update a pending answer in place, or create a new pending revision for an approved one.

    Approved answers are never silently overwritten; rejected answers are immutable.
    """
    existing = _get_owned_answer(db, answer_id, candidate_id)
    if existing.approval_status is ApprovalStatus.REJECTED:
        raise InvalidAnswerTransitionError(
            "Rejected answers cannot be modified. Create a new answer instead."
        )

    existing_cat, existing_ctx = _decode_category(existing.category)
    next_question = _clean_text(question, "Question") if question is not None else existing.question
    next_answer = _clean_text(answer, "Answer")
    next_category = category if category is not None else existing_cat
    next_ctx_input = job_context if job_context is not None else existing_ctx

    normalized_key = normalize_question_key(next_question)
    encoded_category, normalized_ctx = _encode_category(next_category, next_ctx_input)

    if existing.approval_status is ApprovalStatus.PENDING:
        _check_duplicate_active_answer(
            db,
            candidate_id=candidate_id,
            normalized_key=normalized_key,
            job_context=normalized_ctx,
            exclude_answer_id=existing.id,
        )
        try:
            existing.question = next_question
            existing.answer = next_answer
            existing.category = encoded_category
            db.commit()
            db.refresh(existing)
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error("Failed to update pending answer: %s", type(exc).__name__)
            raise AnswerPersistenceError("Failed to update application answer.") from exc
        return _to_view(existing)

    # Approved answer: preserve it intact and record a new pending revision,
    # rejecting duplicates matching any existing active (pending/approved) answer.
    normalized_next_answer = _SPACE_RE.sub(" ", next_answer).strip().lower()
    active_rows = db.scalars(
        select(ApplicationAnswer).where(
            ApplicationAnswer.candidate_id == candidate_id,
            ApplicationAnswer.approval_status.in_(
                [ApprovalStatus.PENDING, ApprovalStatus.APPROVED]
            ),
        )
    ).all()
    for row in active_rows:
        _, row_ctx = _decode_category(row.category)
        if (
            row_ctx == normalized_ctx
            and row.category == encoded_category
            and normalize_question_key(row.question) == normalized_key
            and _SPACE_RE.sub(" ", row.answer).strip().lower() == normalized_next_answer
        ):
            raise DuplicateAnswerError(
                "An identical active answer or pending revision already exists."
            )

    revision = ApplicationAnswer(
        candidate_id=candidate_id,
        question=next_question,
        answer=next_answer,
        category=encoded_category,
        approval_status=ApprovalStatus.PENDING,
    )
    try:
        db.add(revision)
        db.commit()
        db.refresh(revision)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to save answer revision: %s", type(exc).__name__)
        raise AnswerPersistenceError("Failed to create revised answer.") from exc

    return _to_view(revision, superseded_answer_id=existing.id)


def _atomic_transition_answer(
    db: Session,
    *,
    answer_id: uuid.UUID,
    candidate_id: uuid.UUID,
    target_status: ApprovalStatus,
) -> ApplicationAnswer:
    stmt = (
        update(ApplicationAnswer)
        .where(
            ApplicationAnswer.id == answer_id,
            ApplicationAnswer.candidate_id == candidate_id,
            ApplicationAnswer.approval_status == ApprovalStatus.PENDING,
        )
        .values(approval_status=target_status)
    )
    try:
        result = db.execute(stmt)
        if result.rowcount != 1:
            db.rollback()
            existing = db.get(ApplicationAnswer, answer_id)
            if existing is None or existing.candidate_id != candidate_id:
                raise AnswerNotFoundError("Application answer not found.")
            raise InvalidAnswerTransitionError(
                f"Only pending application answers can be transitioned to '{target_status.value}'."
            )
        db.commit()
        refreshed = db.get(ApplicationAnswer, answer_id, populate_existing=True)
        assert refreshed is not None
        return refreshed
    except (AnswerNotFoundError, InvalidAnswerTransitionError):
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Failed to transition application answer status: %s",
            type(exc).__name__,
        )
        raise AnswerPersistenceError(
            "Failed to update application answer status."
        ) from exc


def approve_application_answer(
    db: Session,
    *,
    answer_id: uuid.UUID,
    candidate_id: uuid.UUID,
    explicit_confirmation: bool = False,
) -> AnswerView:
    """Approve a pending answer; requires explicit_confirmation for sensitive answers."""
    record = _get_owned_answer(db, answer_id, candidate_id)
    if record.approval_status is not ApprovalStatus.PENDING:
        raise InvalidAnswerTransitionError(
            "Only pending application answers can be approved."
        )

    view = _to_view(record)
    if view.is_sensitive and not explicit_confirmation:
        raise AnswerValidationError(
            "Sensitive or legally significant answers require explicit confirmation before approval."
        )

    updated = _atomic_transition_answer(
        db,
        answer_id=answer_id,
        candidate_id=candidate_id,
        target_status=ApprovalStatus.APPROVED,
    )
    return _to_view(updated)


def reject_application_answer(
    db: Session,
    *,
    answer_id: uuid.UUID,
    candidate_id: uuid.UUID,
) -> AnswerView:
    """Reject a pending answer while preserving its historical record."""
    updated = _atomic_transition_answer(
        db,
        answer_id=answer_id,
        candidate_id=candidate_id,
        target_status=ApprovalStatus.REJECTED,
    )
    return _to_view(updated)
