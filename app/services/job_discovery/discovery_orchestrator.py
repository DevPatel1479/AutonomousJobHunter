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
    CompanyVerificationStatus,
    DiscoveryTaskStatus,
    DiscoveryTriggerMode,
)
from app.services.job_discovery.adapter import DiscoveryQuery, JobSourceAdapter, JobSourceError
from app.services.job_discovery.ats_discovery import verify_ats_board
from app.services.job_discovery.company_discovery import (
    classify_search_result,
    extract_ats_links_from_html,
    upsert_discovered_company,
)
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
from app.services.job_discovery.sources.greenhouse import GreenhouseBoardAdapter
from app.services.job_discovery.sources.lever import LeverPostingsAdapter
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
    ats_verifier_fn=verify_ats_board,
    use_semantic: bool | None = None,
    worker_id: str | None = None,
    already_claimed: bool = False,
) -> CandidateDiscoveryTask:
    """Execute one durable discovery task across web search, company/ATS discovery, and matching."""
    cfg = settings or get_settings()
    task = db.get(CandidateDiscoveryTask, task_id)
    if task is None:
        raise ValueError("Discovery task not found.")

    now = datetime.now(timezone.utc)
    if not already_claimed:
        task.status = DiscoveryTaskStatus.RUNNING
        task.started_at = now
        task.heartbeat_at = now
        task.attempt_count = (task.attempt_count or 0) + 1
        task.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        db.commit()

    active_adapters = (
        list(adapters)
        if adapters is not None
        else build_configured_adapters(cfg, db=db)
    )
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

    # 2. Optional internet search providers (e.g. self-hosted SearXNG) ->
    #    Company discovery -> Career page -> ATS board discovery & verification -> Job extraction
    pages_fetched = 0
    seen_page_urls: set[str] = set()
    discovered_adapter_keys: set[tuple[str, str]] = set()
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
                cls = classify_search_result(hit)
                if cls.kind in {"search_page", "unrelated"}:
                    continue

                if cls.ats_board is not None:
                    b_key = (cls.ats_board.platform, cls.ats_board.board_id)
                    if b_key not in discovered_adapter_keys:
                        discovered_adapter_keys.add(b_key)
                        ver_ats = await ats_verifier_fn(cls.ats_board)
                        c_status = (
                            CompanyVerificationStatus.VERIFIED
                            if ver_ats.verified
                            else (
                                CompanyVerificationStatus.PARTIAL
                                if ver_ats.partial
                                else CompanyVerificationStatus.UNAVAILABLE
                            )
                        )
                        upsert_discovered_company(
                            db,
                            name=cls.company_name or cls.ats_board.board_id.title(),
                            career_page_url=cls.career_page_url,
                            ats_platform=cls.ats_board.platform,
                            ats_board_id=cls.ats_board.board_id,
                            discovery_source_url=hit.url,
                            evidence=cls.evidence,
                            status=c_status,
                            last_error=ver_ats.error,
                        )
                        if ver_ats.verified and adapters is None:
                            new_adapter = (
                                GreenhouseBoardAdapter(cls.ats_board.board_id)
                                if cls.ats_board.platform == "greenhouse"
                                else LeverPostingsAdapter(cls.ats_board.board_id)
                            )
                            kw = str(q.get("keywords") or "").strip() or "engineer"
                            _, fetched, ok_jobs, err = await _run_adapter(new_adapter, kw, q.get("location"))
                            sources_used.add(new_adapter.source_name)
                            discovered_urls += fetched
                            verified_jobs += ok_jobs
                            if err:
                                failed_count += 1
                    continue

                # Fetch career page or job listing page safely
                pages_fetched += 1
                try:
                    page = await page_fetcher_fn(hit.url, source_name=provider.provider_name)
                    if cls.company_name:
                        # Scan career pages for embedded Greenhouse/Lever board links
                        found_boards = extract_ats_links_from_html(page.html, page.final_url)
                        first_board = found_boards[0] if found_boards else None
                        upsert_discovered_company(
                            db,
                            name=cls.company_name,
                            official_website=cls.official_website,
                            career_page_url=cls.career_page_url,
                            ats_platform=first_board.platform if first_board else None,
                            ats_board_id=first_board.board_id if first_board else None,
                            discovery_source_url=hit.url,
                            evidence=cls.evidence,
                            status=CompanyVerificationStatus.DISCOVERED,
                        )
                        for b in found_boards[:2]:
                            b_key = (b.platform, b.board_id)
                            if b_key not in discovered_adapter_keys:
                                discovered_adapter_keys.add(b_key)
                                ver_ats = await ats_verifier_fn(b)
                                upsert_discovered_company(
                                    db,
                                    name=cls.company_name,
                                    official_website=cls.official_website,
                                    career_page_url=page.final_url,
                                    ats_platform=b.platform,
                                    ats_board_id=b.board_id,
                                    discovery_source_url=page.final_url,
                                    evidence=f"Found {b.platform} link on {page.final_url}",
                                    status=(
                                        CompanyVerificationStatus.VERIFIED
                                        if ver_ats.verified
                                        else CompanyVerificationStatus.NEEDS_REVIEW
                                    ),
                                    last_error=ver_ats.error,
                                )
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
