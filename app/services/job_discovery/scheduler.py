from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.models import (
    Candidate,
    CandidateDiscoveryTask,
    DiscoveryTaskStatus,
    DiscoveryTriggerMode,
    ResumeVersion,
)
from app.services.job_discovery.discovery_orchestrator import (
    enqueue_discovery_task,
    execute_discovery_task,
)

logger = logging.getLogger(__name__)


def recover_stale_tasks(
    db: Session,
    *,
    stale_after_minutes: int = 15,
    now: datetime | None = None,
) -> int:
    """Requeue or fail abandoned RUNNING tasks whose heartbeat/start went stale."""
    current = now or datetime.now(timezone.utc)
    cutoff = current - timedelta(minutes=stale_after_minutes)
    stale_rows = db.scalars(
        select(CandidateDiscoveryTask).where(
            CandidateDiscoveryTask.status == DiscoveryTaskStatus.RUNNING,
            or_(
                CandidateDiscoveryTask.heartbeat_at < cutoff,
                (CandidateDiscoveryTask.heartbeat_at.is_(None))
                & (CandidateDiscoveryTask.started_at < cutoff),
            ),
        )
    ).all()
    recovered = 0
    for row in stale_rows:
        if row.attempt_count < row.max_attempts:
            backoff_min = min(60, 2 ** max(0, row.attempt_count))
            row.status = DiscoveryTaskStatus.QUEUED
            row.retry_after_at = current + timedelta(minutes=backoff_min)
            row.worker_id = None
            row.error_summary = "Recovered stale running task for retry."
        else:
            row.status = DiscoveryTaskStatus.FAILED
            row.completed_at = current
            row.worker_id = None
            row.error_summary = "Task abandoned after exceeding max_attempts."
        recovered += 1
    if recovered:
        db.commit()
    return recovered


def claim_queued_task(
    db: Session,
    task_id: uuid.UUID,
    worker_id: str,
    *,
    now: datetime | None = None,
) -> bool:
    """Atomically claim a QUEUED task so multiple workers cannot double-execute it."""
    current = now or datetime.now(timezone.utc)
    result = db.execute(
        update(CandidateDiscoveryTask)
        .where(
            CandidateDiscoveryTask.id == task_id,
            CandidateDiscoveryTask.status == DiscoveryTaskStatus.QUEUED,
            or_(
                CandidateDiscoveryTask.retry_after_at.is_(None),
                CandidateDiscoveryTask.retry_after_at <= current,
            ),
        )
        .values(
            status=DiscoveryTaskStatus.RUNNING,
            started_at=current,
            heartbeat_at=current,
            worker_id=worker_id,
            attempt_count=CandidateDiscoveryTask.attempt_count + 1,
        )
    )
    db.commit()
    return result.rowcount == 1


def schedule_task_retry(
    db: Session,
    task: CandidateDiscoveryTask,
    *,
    reason: str,
    permanent: bool = False,
    now: datetime | None = None,
) -> None:
    """Apply bounded exponential backoff retry or mark permanent failure."""
    current = now or datetime.now(timezone.utc)
    if permanent or task.attempt_count >= task.max_attempts:
        task.status = DiscoveryTaskStatus.FAILED
        task.completed_at = current
        task.retry_after_at = None
        task.worker_id = None
        task.error_summary = reason[:1000]
    else:
        backoff_min = min(60, 2 ** max(0, task.attempt_count))
        task.status = DiscoveryTaskStatus.QUEUED
        task.retry_after_at = current + timedelta(minutes=backoff_min)
        task.worker_id = None
        task.error_summary = f"Retry scheduled in {backoff_min}m: {reason}"[:1000]
    db.commit()


def find_due_candidate_ids(
    db: Session,
    *,
    now: datetime | None = None,
    limit: int = 10,
) -> list[uuid.UUID]:
    """Identify active candidates due for periodic discovery without duplicates."""
    current = now or datetime.now(timezone.utc)
    active_subq = (
        select(CandidateDiscoveryTask.candidate_id)
        .where(
            CandidateDiscoveryTask.status.in_(
                [DiscoveryTaskStatus.QUEUED, DiscoveryTaskStatus.RUNNING]
            )
        )
        .scalar_subquery()
    )
    last_sched_subq = (
        select(
            CandidateDiscoveryTask.candidate_id,
            func.max(CandidateDiscoveryTask.next_scheduled_at).label("next_due"),
        )
        .group_by(CandidateDiscoveryTask.candidate_id)
        .subquery()
    )
    has_resume_subq = (
        select(ResumeVersion.candidate_id)
        .where(ResumeVersion.is_active.is_(True))
        .distinct()
        .scalar_subquery()
    )
    stmt = (
        select(Candidate.id)
        .outerjoin(last_sched_subq, last_sched_subq.c.candidate_id == Candidate.id)
        .where(
            Candidate.id.in_(has_resume_subq),
            Candidate.id.not_in(active_subq),
            (last_sched_subq.c.next_due.is_(None))
            | (last_sched_subq.c.next_due <= current),
        )
        .order_by(last_sched_subq.c.next_due.asc().nulls_first(), Candidate.id.asc())
        .limit(limit)
    )
    return list(db.scalars(stmt).all())


async def run_scheduled_discovery_tick(
    db: Session,
    *,
    settings: Settings | None = None,
    worker_id: str | None = None,
) -> list[CandidateDiscoveryTask]:
    """Recover stale work, claim due tasks atomically, and run up to the configured cap."""
    cfg = settings or get_settings()
    eff_worker = worker_id or f"sched-{uuid.uuid4().hex[:8]}"
    recover_stale_tasks(db, stale_after_minutes=cfg.discovery_task_stale_minutes)

    due_ids = find_due_candidate_ids(db, limit=cfg.discovery_max_scheduled_candidates)
    completed: list[CandidateDiscoveryTask] = []
    for cid in due_ids:
        task, created = enqueue_discovery_task(
            db,
            cid,
            trigger_mode=DiscoveryTriggerMode.SCHEDULED,
            schedule_interval_hours=cfg.discovery_schedule_interval_hours,
            max_queries=cfg.discovery_max_queries_per_run,
        )
        if not created:
            continue
        if not claim_queued_task(db, task.id, eff_worker):
            continue
        try:
            finished = await execute_discovery_task(
                db,
                task.id,
                settings=cfg,
                worker_id=eff_worker,
                already_claimed=True,
            )
            completed.append(finished)
        except Exception as exc:
            logger.warning("Scheduled discovery task failed: %s", type(exc).__name__)
            schedule_task_retry(db, task, reason=type(exc).__name__)
    return completed
