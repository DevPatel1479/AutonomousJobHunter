from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import DiscoveryRun, DiscoveryRunStatus, EmploymentType, Job, WorkMode
from app.schemas.job import NormalizedJobRecord
from app.services.job_discovery.adapter import (
    DiscoveryQuery,
    JobSourceAdapter,
    JobSourceError,
)
from app.services.job_discovery.deduplication import (
    JobFingerprint,
    find_duplicate_job,
)

logger = logging.getLogger(__name__)

_MAX_ERROR_SUMMARY_LEN = 1000
_MAX_PAGES_HARD_CAP = 10
_MAX_CONSERVATIVE_PRELOAD = 500


def _fingerprint_from_job(job: Job) -> JobFingerprint:
    return JobFingerprint(
        job_id=str(job.id),
        source_name=job.source_name,
        external_job_id=job.external_job_id,
        canonical_url=job.canonical_url,
        title=job.title,
        company_name=job.company_name,
        location=job.location,
        work_mode=job.work_mode,
        employment_type=job.employment_type,
        description=job.description,
    )


def _fingerprint_from_record(rec: NormalizedJobRecord) -> JobFingerprint:
    return JobFingerprint(
        source_name=rec.source_name,
        external_job_id=rec.external_job_id,
        canonical_url=rec.canonical_url,
        title=rec.title,
        company_name=rec.company_name,
        location=rec.location,
        work_mode=rec.work_mode,
        employment_type=rec.employment_type,
        description=rec.description,
    )


def _normalize_dt_for_compare(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _merge_non_destructively(
    existing: Job,
    incoming: NormalizedJobRecord,
    now: datetime,
) -> bool:
    """Update last_seen_at and fill/refresh fields without erasing useful data.

    Returns True if any meaningful content field changed (beyond last_seen_at).
    """
    changed = False
    existing.last_seen_at = now

    for field in (
        "title",
        "company_name",
        "location",
        "description",
        "original_url",
        "canonical_url",
        "salary_currency",
    ):
        new_val = getattr(incoming, field)
        old_val = getattr(existing, field)
        if new_val and (not old_val or new_val != old_val):
            setattr(existing, field, new_val)
            changed = True

    if (
        incoming.work_mode is not WorkMode.UNKNOWN
        and incoming.work_mode != existing.work_mode
    ):
        existing.work_mode = incoming.work_mode
        changed = True

    if (
        incoming.employment_type is not EmploymentType.UNKNOWN
        and incoming.employment_type != existing.employment_type
    ):
        existing.employment_type = incoming.employment_type
        changed = True

    if incoming.required_skills and incoming.required_skills != existing.required_skills:
        existing.required_skills = incoming.required_skills
        changed = True

    for num_field in (
        "experience_min",
        "experience_max",
        "salary_min",
        "salary_max",
    ):
        new_val = getattr(incoming, num_field)
        if new_val is not None and new_val != getattr(existing, num_field):
            setattr(existing, num_field, new_val)
            changed = True

    for dt_field in ("published_at", "expires_at"):
        new_dt = getattr(incoming, dt_field)
        old_dt = getattr(existing, dt_field)
        if new_dt is not None and _normalize_dt_for_compare(new_dt) != _normalize_dt_for_compare(old_dt):
            setattr(existing, dt_field, new_dt)
            changed = True

    return changed


def _preload_existing_jobs(
    db: Session,
    source_name: str,
    records: list[NormalizedJobRecord],
) -> tuple[dict[str, Job], list[JobFingerprint]]:
    """Batch-load potentially matching jobs for one page (avoids N+1 queries)."""
    ext_ids = {r.external_job_id for r in records if r.external_job_id}
    urls = {r.canonical_url for r in records if r.canonical_url}

    conditions = []
    if ext_ids:
        conditions.append(Job.external_job_id.in_(ext_ids))
    if urls:
        conditions.append(Job.canonical_url.in_(urls))

    jobs_by_id: dict[str, Job] = {}
    if conditions:
        matched = db.scalars(
            select(Job).where(Job.source_name == source_name, or_(*conditions))
        ).all()
        for job in matched:
            jobs_by_id[str(job.id)] = job

    # Only preload recent null-external-id rows if any incoming record lacks external_job_id.
    if any(not r.external_job_id for r in records):
        fallback_rows = db.scalars(
            select(Job)
            .where(
                Job.source_name == source_name,
                Job.external_job_id.is_(None),
            )
            .order_by(Job.last_seen_at.desc())
            .limit(_MAX_CONSERVATIVE_PRELOAD)
        ).all()
        for job in fallback_rows:
            jobs_by_id.setdefault(str(job.id), job)

    fingerprints = [_fingerprint_from_job(job) for job in jobs_by_id.values()]
    return jobs_by_id, fingerprints


def _build_error_summary(errors: list[str]) -> str | None:
    if not errors:
        return None
    joined = "; ".join(errors)
    if len(joined) <= _MAX_ERROR_SUMMARY_LEN:
        return joined
    return joined[: _MAX_ERROR_SUMMARY_LEN - 3] + "..."


async def ingest_jobs_from_adapter(
    db: Session,
    adapter: JobSourceAdapter,
    query: DiscoveryQuery,
    *,
    max_pages: int = 1,
) -> DiscoveryRun:
    """Execute a bounded, idempotent discovery run and persist accurate audit stats."""
    bounded_pages = max(1, min(max_pages, _MAX_PAGES_HARD_CAP))
    started_at = datetime.now(timezone.utc)

    run = DiscoveryRun(
        source_name=adapter.source_name,
        status=DiscoveryRunStatus.RUNNING,
        started_at=started_at,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    fetched_count = 0
    inserted_count = 0
    updated_count = 0
    duplicate_count = 0
    failed_count = 0
    errors: list[str] = []
    page_error_occurred = False

    current_query = query
    for page_index in range(bounded_pages):
        try:
            page = await adapter.fetch_page(current_query)
        except JobSourceError as exc:
            page_error_occurred = True
            failed_count += 1
            errors.append(f"page_{page_index + 1}:{type(exc).__name__}:{exc.message[:160]}")
            logger.warning(
                "Job discovery fetch failed source=%s page=%d error=%s",
                adapter.source_name,
                page_index + 1,
                type(exc).__name__,
            )
            break
        except Exception as exc:
            page_error_occurred = True
            failed_count += 1
            errors.append(f"page_{page_index + 1}:unexpected:{type(exc).__name__}")
            logger.error(
                "Unexpected discovery fetch error source=%s page=%d error=%s",
                adapter.source_name,
                page_index + 1,
                type(exc).__name__,
            )
            break

        fetched_count += page.raw_count
        failed_count += page.failed_count
        for err in page.errors:
            if len(errors) < 20:
                errors.append(err[:160])

        now = datetime.now(timezone.utc)
        jobs_by_id, existing_fps = _preload_existing_jobs(
            db,
            adapter.source_name,
            page.records,
        )

        for record in page.records:
            fp = _fingerprint_from_record(record)
            dedup = find_duplicate_job(fp, existing_fps)

            if dedup.is_duplicate and dedup.matched_job_id is not None:
                duplicate_count += 1
                existing_job = jobs_by_id.get(dedup.matched_job_id)
                if existing_job is not None:
                    try:
                        with db.begin_nested():
                            if _merge_non_destructively(existing_job, record, now):
                                updated_count += 1
                    except SQLAlchemyError as exc:
                        failed_count += 1
                        if len(errors) < 20:
                            errors.append(f"update_error:{type(exc).__name__}")
                continue

            new_job = Job(
                title=record.title,
                company_name=record.company_name,
                location=record.location,
                work_mode=record.work_mode,
                employment_type=record.employment_type,
                description=record.description,
                required_skills=record.required_skills,
                experience_min=record.experience_min,
                experience_max=record.experience_max,
                salary_min=record.salary_min,
                salary_max=record.salary_max,
                salary_currency=record.salary_currency,
                original_url=record.original_url,
                canonical_url=record.canonical_url,
                source_name=record.source_name,
                external_job_id=record.external_job_id,
                first_discovered_at=now,
                last_seen_at=now,
                published_at=record.published_at,
                expires_at=record.expires_at,
            )
            try:
                with db.begin_nested():
                    db.add(new_job)
                    db.flush()
                inserted_count += 1
                jobs_by_id[str(new_job.id)] = new_job
                existing_fps.append(_fingerprint_from_job(new_job))
            except IntegrityError:
                # Concurrent insert won the unique (source_name, external_job_id) race.
                duplicate_count += 1
            except SQLAlchemyError as exc:
                failed_count += 1
                if len(errors) < 20:
                    errors.append(f"insert_error:{type(exc).__name__}")

        try:
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            page_error_occurred = True
            failed_count += 1
            errors.append(f"page_commit_error:{type(exc).__name__}")
            logger.error(
                "Job ingestion page commit failed source=%s error=%s",
                adapter.source_name,
                type(exc).__name__,
            )
            break

        if not page.has_more or (page.next_cursor is None and page.next_page is None):
            break

        current_query = DiscoveryQuery(
            keywords=query.keywords,
            location=query.location,
            work_mode=query.work_mode,
            page=page.next_page if page.next_page is not None else current_query.page + 1,
            page_size=query.page_size,
            cursor=page.next_cursor,
            timeout_seconds=query.timeout_seconds,
        )

    # Honest terminal status classification.
    if failed_count == 0 and not page_error_occurred:
        final_status = DiscoveryRunStatus.COMPLETED
    elif inserted_count > 0 or updated_count > 0 or duplicate_count > 0:
        final_status = DiscoveryRunStatus.PARTIAL
    else:
        final_status = DiscoveryRunStatus.FAILED

    run.status = final_status
    run.completed_at = datetime.now(timezone.utc)
    run.fetched_count = fetched_count
    run.inserted_count = inserted_count
    run.updated_count = updated_count
    run.duplicate_count = duplicate_count
    run.failed_count = failed_count
    run.error_summary = _build_error_summary(errors)

    try:
        db.commit()
        db.refresh(run)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed to finalize DiscoveryRun: %s", type(exc).__name__)
        raise

    return run


def persist_verified_records(
    db: Session,
    records: list[NormalizedJobRecord],
) -> tuple[int, int]:
    """Persist verified extracted job records idempotently reusing dedup/merge helpers.

    Returns `(inserted_count, updated_count)`.
    """
    if not records:
        return (0, 0)
    now = datetime.now(timezone.utc)
    inserted = 0
    updated = 0
    by_source: dict[str, list[NormalizedJobRecord]] = {}
    for rec in records:
        by_source.setdefault(rec.source_name, []).append(rec)

    for source_name, group in by_source.items():
        jobs_by_id, fps = _preload_existing_jobs(db, source_name, group)
        for rec in group:
            dup = find_duplicate_job(_fingerprint_from_record(rec), fps)
            if dup is not None and dup.existing_job_id is not None:
                existing = jobs_by_id.get(dup.existing_job_id)
                if existing is not None and _merge_non_destructively(existing, rec, now):
                    updated += 1
                continue
            job = Job(
                title=rec.title,
                company_name=rec.company_name,
                location=rec.location,
                work_mode=rec.work_mode,
                employment_type=rec.employment_type,
                description=rec.description,
                required_skills=rec.required_skills,
                experience_min=rec.experience_min,
                experience_max=rec.experience_max,
                salary_min=rec.salary_min,
                salary_max=rec.salary_max,
                salary_currency=rec.salary_currency,
                original_url=rec.original_url,
                canonical_url=rec.canonical_url,
                source_name=rec.source_name,
                external_job_id=rec.external_job_id,
                first_discovered_at=now,
                last_seen_at=now,
                published_at=rec.published_at,
                expires_at=rec.expires_at,
            )
            try:
                with db.begin_nested():
                    db.add(job)
                    db.flush()
                inserted += 1
                jobs_by_id[str(job.id)] = job
                fps.append(_fingerprint_from_job(job))
            except IntegrityError:
                pass
    if inserted > 0 or updated > 0:
        db.commit()
    return (inserted, updated)
