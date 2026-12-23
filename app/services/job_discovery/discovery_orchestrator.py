from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings, get_settings
from app.models import (
    Candidate,
    CandidateDiscoveryTask,
    DiscoveryTaskStatus,
    DiscoveryTriggerMode,
)
from app.services.job_discovery.adapter import DiscoveryQuery, JobSourceAdapter, JobSourceError
from app.services.job_discovery.ingestion import ingest_jobs_from_adapter, persist_verified_records
from app.services.job_discovery.job_extractor import extract_job_from_html
from app.services.job_discovery.job_verifier import verify_job_record
from app.services.job_discovery.page_fetcher import fetch_job_page
from app.services.job_discovery.search_planner import CandidateSearchPlan, build_search_plan
from app.services.job_discovery.search_provider import SearchProvider
from app.services.job_discovery.source_registry import (
    build_configured_adapters,
    build_configured_search_providers,
)
from app.services.job_matching.service import (
    build_candidate_match_input,
    run_matching_for_candidate,
)
from app.services.semantic_matching.semantic_config import SemanticConfig

logger = logging.getLogger(__name__)


def _load_candidate_for_plan(db: Session, candidate_id: uuid.UUID) -> Candidate | None:
    stmt = (
        select(Candidate)
        .where(Candidate.id == candidate_id)
        .options(
            selectinload(Candidate.resume_versions),
            selectinload(Candidate.memories),
        )
    )
    return db.scalar(stmt)


def get_previous_queries(db: Session, candidate_id: uuid.UUID, *, limit_tasks: int = 5) -> set[str]:
    rows = db.scalars(
        select(CandidateDiscoveryTask.planned_queries)
        .where(CandidateDiscoveryTask.candidate_id == candidate_id)
        .order_by(CandidateDiscoveryTask.created_at.desc())
        .limit(limit_tasks)
    ).all()
    seen: set[str] = set()
    for q_list in rows:
        if isinstance(q_list, list):
            for entry in q_list:
                if isinstance(entry, dict) and entry.get("query_text"):
                    seen.add(str(entry["query_text"]))
    return seen


def plan_candidate_discovery(
    db: Session,
    candidate_id: uuid.UUID,
    *,
    max_queries: int = 6,
) -> CandidateSearchPlan:
    candidate = _load_candidate_for_plan(db, candidate_id)
    if candidate is None:
        raise ValueError("Candidate not found.")
    cand_input = build_candidate_match_input(candidate)
    prev = get_previous_queries(db, candidate_id)
    return build_search_plan(cand_input, previous_queries=prev, max_queries=max_queries)


def enqueue_discovery_task(
    db: Session,
    candidate_id: uuid.UUID,
    *,
    trigger_mode: DiscoveryTriggerMode,
    resume_version_id: uuid.UUID | None = None,
    schedule_interval_hours: int = 24,
    max_queries: int = 6,
) -> tuple[CandidateDiscoveryTask, bool]:
    """Create a durable queued task unless an active queued/running task already exists.

    Returns `(task, created)`. Safe under concurrent resume uploads or API calls
    thanks to partial unique index `uq_candidate_discovery_active_task`.
    """
    existing = db.scalar(
        select(CandidateDiscoveryTask).where(
            CandidateDiscoveryTask.candidate_id == candidate_id,
            CandidateDiscoveryTask.status.in_(
                [DiscoveryTaskStatus.QUEUED, DiscoveryTaskStatus.RUNNING]
            ),
        )
    )
    if existing is not None:
        return (existing, False)

    plan = plan_candidate_discovery(db, candidate_id, max_queries=max_queries)
    now = datetime.now(timezone.utc)
    task = CandidateDiscoveryTask(
        candidate_id=candidate_id,
        resume_version_id=resume_version_id,
        trigger_mode=trigger_mode,
        status=DiscoveryTaskStatus.QUEUED,
        planned_queries=[
            {
                **asdict(q),
                "work_mode": q.work_mode.value if q.work_mode is not None else None,
            }
            for q in plan.queries
        ],
        assumptions=plan.assumptions,
        queries_count=len(plan.queries),
        next_scheduled_at=now + timedelta(hours=schedule_interval_hours),
    )
    try:
        db.add(task)
        db.commit()
        db.refresh(task)
        return (task, True)
    except IntegrityError:
        db.rollback()
        existing = db.scalar(
            select(CandidateDiscoveryTask).where(
                CandidateDiscoveryTask.candidate_id == candidate_id,
                CandidateDiscoveryTask.status.in_(
                    [DiscoveryTaskStatus.QUEUED, DiscoveryTaskStatus.RUNNING]
                ),
            )
        )
        if existing is not None:
            return (existing, False)
        raise


async def execute_discovery_task(
    db: Session,
    task_id: uuid.UUID,
    *,
    settings: Settings | None = None,
    adapters: list[JobSourceAdapter] | None = None,
    search_providers: list[SearchProvider] | None = None,
    page_fetcher_fn=fetch_job_page,
    use_semantic: bool | None = None,
    worker_id: str | None = None,
) -> CandidateDiscoveryTask:
    """Execute one durable discovery task across independent sources and run matching."""
    cfg = settings or get_settings()
    task = db.get(CandidateDiscoveryTask, task_id)
    if task is None:
        raise ValueError("Discovery task not found.")

    now = datetime.now(timezone.utc)
    task.status = DiscoveryTaskStatus.RUNNING
    task.started_at = now
    task.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
    db.commit()

    active_adapters = adapters if adapters is not None else build_configured_adapters(cfg)
    active_providers = (
        search_providers if search_providers is not None else build_configured_search_providers(cfg)
    )
    queries = list(task.planned_queries or [])[: cfg.discovery_max_queries_per_run]
    sem = asyncio.Semaphore(cfg.discovery_max_concurrency)

    sources_used: set[str] = set()
    errors: list[str] = []
    discovered_urls = 0
    verified_jobs = 0
    failed_count = 0

    # 1. Run structured permitted adapters (Greenhouse, Lever, Jobicy)
    async def _run_adapter(adapter: JobSourceAdapter, kw: str, loc: str | None) -> tuple[str, int, int, str | None]:
        async with sem:
            try:
                run = await ingest_jobs_from_adapter(
                    db=db,
                    adapter=adapter,
                    query=DiscoveryQuery(
                        keywords=kw,
                        location=loc,
                        page_size=cfg.discovery_max_results_per_query,
                    ),
                    max_pages=1,
                )
                return (adapter.source_name, run.fetched_count, run.inserted_count + run.updated_count, run.error_summary)
            except JobSourceError as exc:
                return (adapter.source_name, 0, 0, f"{adapter.source_name}: {exc.message}")
            except Exception as exc:
                return (adapter.source_name, 0, 0, f"{adapter.source_name}: {type(exc).__name__}")

    # Run primary query keyword per adapter (bounded; avoids hammering APIs with near-duplicate calls)
    unique_kws: list[tuple[str, str | None]] = []
    seen_kw: set[str] = set()
    for q in queries:
        kw = str(q.get("keywords") or "").strip()
        if kw and kw.lower() not in seen_kw:
            seen_kw.add(kw.lower())
            unique_kws.append((kw, q.get("location")))
    for adapter in active_adapters:
        sources_used.add(adapter.source_name)
        for kw, loc in unique_kws[:2]:
            src, fetched, ok_jobs, err = await _run_adapter(adapter, kw, loc)
            discovered_urls += fetched
            verified_jobs += ok_jobs
            if err:
                failed_count += 1
                if len(errors) < 8:
                    errors.append(err[:180])

    # 2. Optional internet search providers (e.g. self-hosted SearXNG) + safe HTML/JSON-LD extraction
    pages_fetched = 0
    seen_page_urls: set[str] = set()
    for provider in active_providers:
        sources_used.add(provider.provider_name)
        for q in queries[:2]:
            q_text = str(q.get("query_text") or "").strip()
            if not q_text:
                continue
            try:
                hits = await provider.search(
                    q_text,
                    max_results=cfg.discovery_max_results_per_query,
                )
            except Exception as exc:
                failed_count += 1
                if len(errors) < 8:
                    errors.append(f"{provider.provider_name}: {type(exc).__name__}")
                continue
            for hit in hits:
                if pages_fetched >= cfg.discovery_max_pages_per_run:
                    break
                if hit.url in seen_page_urls:
                    continue
                seen_page_urls.add(hit.url)
                discovered_urls += 1
                pages_fetched += 1
                try:
                    page = await page_fetcher_fn(hit.url, source_name=provider.provider_name)
                    ext = extract_job_from_html(
                        page.html,
                        source_url=page.final_url,
                        source_name=provider.provider_name,
                    )
                    ver = verify_job_record(
                        ext.record,
                        extraction_confidence=ext.extraction_confidence,
                        suspicious_flags=ext.suspicious_flags,
                        redirected_hosts=page.redirected_hosts,
                    )
                    if ext.record is not None and ver.status.value in {"verified", "extracted"}:
                        ins, upd = persist_verified_records(db, [ext.record])
                        verified_jobs += ins + upd
                except Exception as exc:
                    failed_count += 1
                    if len(errors) < 8:
                        errors.append(f"page_fetch: {type(exc).__name__}")

    # 3. Hand off to existing deterministic/hybrid matching engine!
    sem_cfg = SemanticConfig.from_settings(cfg)
    if use_semantic is not None:
        from dataclasses import replace

        sem_cfg = replace(sem_cfg, enabled=use_semantic)

    matched_count = 0
    try:
        match_res = run_matching_for_candidate(
            db,
            task.candidate_id,
            max_jobs=50,
            semantic_config=sem_cfg,
        )
        matched_count = match_res.created_count + match_res.updated_count + match_res.unchanged_count
    except Exception as exc:
        failed_count += 1
        errors.append(f"matching: {type(exc).__name__}")
        logger.warning("Discovery matching handoff failed: %s", type(exc).__name__)

    task.sources_used = sorted(sources_used)
    task.discovered_urls_count = discovered_urls
    task.verified_jobs_count = verified_jobs
    task.matched_jobs_count = matched_count
    task.failed_count = failed_count
    task.error_summary = "; ".join(errors)[:1000] if errors else None
    task.completed_at = datetime.now(timezone.utc)
    task.next_scheduled_at = task.completed_at + timedelta(hours=cfg.discovery_schedule_interval_hours)

    if failed_count == 0:
        task.status = DiscoveryTaskStatus.COMPLETED
    elif verified_jobs > 0 or matched_count > 0:
        task.status = DiscoveryTaskStatus.PARTIAL
    else:
        task.status = DiscoveryTaskStatus.FAILED

    db.commit()
    db.refresh(task)
    return task
