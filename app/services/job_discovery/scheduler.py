from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import func, select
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


def find_due_candidate_ids(
    db: Session,
    *,
    now: datetime | None = None,
    limit: int = 10,
) -> list[uuid.UUID]:
    """Identify active candidates due for periodic discovery without duplicates.

    Excludes any candidate with a currently QUEUED or RUNNING task.
    """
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
    """Enqueue and run due scheduled discovery tasks up to the configured cap."""
    cfg = settings or get_settings()
    due_ids = find_due_candidate_ids(
        db,
        limit=cfg.discovery_max_scheduled_candidates,
    )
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
        try:
            finished = await execute_discovery_task(
                db,
                task.id,
                settings=cfg,
                worker_id=worker_id,
            )
            completed.append(finished)
        except Exception as exc:
            logger.warning("Scheduled discovery task failed: %s", type(exc).__name__)
    return completed
