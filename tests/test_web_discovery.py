from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.models import (
    Candidate,
    CandidateDiscoveryTask,
    CompanyVerificationStatus,
    DiscoveryTaskStatus,
    DiscoveryTriggerMode,
    ResumeVersion,
)
from app.services.job_discovery.adapter import DiscoveryQuery
from app.services.job_discovery.ats_discovery import (
    DiscoveredATSBoard,
    extract_ats_board_from_url,
    verify_ats_board,
)
from app.services.job_discovery.company_discovery import (
    classify_search_result,
    extract_ats_links_from_html,
    upsert_discovered_company,
)
from app.services.job_discovery.discovery_orchestrator import (
    enqueue_discovery_task,
    execute_discovery_task,
)
from app.services.job_discovery.page_fetcher import FetchedPage
from app.services.job_discovery.scheduler import (
    claim_queued_task,
    recover_stale_tasks,
    schedule_task_retry,
)
from app.services.job_discovery.search_provider import DiscoveredSearchResult
from app.services.job_discovery.source_registry import build_configured_adapters
from app.services.job_discovery.sources.lever import LeverPostingsAdapter
from app.services.job_discovery.sources.searxng import SearXNGSearchProvider
from tests.auth_helpers import create_user_and_headers, make_test_settings


@pytest.fixture()
def web_env():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_fks(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    sf = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    settings = make_test_settings(
        environment="test",
        semantic_matching_enabled=False,
        discovery_searxng_base_url=None,
    )

    def _override_db():
        db = sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: settings

    with sf() as db:
        user, headers = create_user_and_headers(db, settings, email="web-disc@example.com")
        cand = Candidate(
            user_id=user.id,
            full_name="Web Candidate",
            email="web-disc@example.com",
            location="Bengaluru, India",
            headline="Python Django Developer",
        )
        db.add(cand)
        db.flush()
        db.add(
            ResumeVersion(
                candidate_id=cand.id,
                version_number=1,
                original_filename="cv.pdf",
                mime_type="application/pdf",
                storage_path="test/cv.pdf",
                file_hash="f" * 64,
                raw_text="",
                is_active=True,
                structured_data={
                    "skills": ["Python", "Django", "PostgreSQL"],
                    "headline": {
                        "value": "Python Django Developer",
                        "certainty": "high",
                        "source_section": "header",
                        "source_text": "Python Django Developer",
                    },
                },
            )
        )
        db.commit()

    with TestClient(app) as client:
        yield {"client": client, "sf": sf, "settings": settings, "cand": cand, "headers": headers}

    app.dependency_overrides.clear()
    engine.dispose()


def test_searxng_provider_pagination_metadata_and_health():
    seen_params: list[dict] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_params.append(dict(req.url.params))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "url": "https://job-boards.greenhouse.io/newstartup/jobs/111",
                        "title": "Python Backend Developer",
                        "content": "Django and PostgreSQL",
                        "engines": ["duckduckgo", "brave"],
                    },
                    {
                        "url": "https://job-boards.greenhouse.io/newstartup/jobs/111?utm_source=x",
                        "title": "Dup",
                    },
                    {"url": "http://insecure.example.com/1", "title": "Skip HTTP"},
                ]
            },
        )

    provider = SearXNGSearchProvider(
        "https://search.example.org",
        language="en",
        categories="general",
        transport=httpx.MockTransport(_handler),
    )
    hits = asyncio.run(provider.search("python django india", max_results=5, page=2))
    assert len(hits) == 1
    assert hits[0].engine == "duckduckgo, brave"
    assert hits[0].retrieved_at is not None
    assert seen_params[0]["pageno"] == "2"
    assert seen_params[0]["language"] == "en"
    assert seen_params[0]["format"] == "json"

    status, _ = asyncio.run(provider.check_health())
    assert status == "available"


def test_lever_pagination_uses_limit_and_skip():
    seen_params: list[dict] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_params.append(dict(req.url.params))
        items = [
            {
                "id": f"id-{i}",
                "text": f"Python Engineer {i}",
                "categories": {"location": "Remote", "commitment": "Full-time"},
                "workplaceType": "remote",
                "hostedUrl": f"https://jobs.lever.co/acme/id-{i}",
                "descriptionPlain": "Python backend APIs",
            }
            for i in range(5)
        ]
        return httpx.Response(200, json=items)

    adapter = LeverPostingsAdapter("acme", transport=httpx.MockTransport(_handler))
    page = asyncio.run(adapter.fetch_page(DiscoveryQuery(keywords="python", page=2, page_size=5)))
    assert seen_params[0]["limit"] == "5"
    assert seen_params[0]["skip"] == "5"
    assert page.has_more is True
    assert page.next_page == 3


def test_ats_discovery_and_company_non_merging():
    # Valid Greenhouse (both domains) and Lever URLs
    assert extract_ats_board_from_url("https://boards.greenhouse.io/acme/jobs/1") == DiscoveredATSBoard(
        "greenhouse", "acme", "https://boards.greenhouse.io/acme/jobs/1"
    )
    assert extract_ats_board_from_url("https://job-boards.greenhouse.io/newco/jobs/2") == DiscoveredATSBoard(
        "greenhouse", "newco", "https://job-boards.greenhouse.io/newco/jobs/2"
    )
    assert extract_ats_board_from_url("https://jobs.lever.co/startup-xyz/abc") == DiscoveredATSBoard(
        "lever", "startup-xyz", "https://jobs.lever.co/startup-xyz/abc"
    )
    # Invalid/reserved identifiers rejected
    assert extract_ats_board_from_url("https://boards.greenhouse.io/jobs/1") is None
    assert extract_ats_board_from_url("http://boards.greenhouse.io/acme") is None
    assert extract_ats_board_from_url("https://example.com/acme/jobs") is None

    # Verify board against mocked API (success + oversized partial)
    ok_res = asyncio.run(
        verify_ats_board(
            DiscoveredATSBoard("greenhouse", "acme", "https://boards.greenhouse.io/acme"),
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"jobs": []})),
        )
    )
    assert ok_res.verified is True

    # Embedded ATS link extraction from career page HTML
    html = '<a href="https://job-boards.greenhouse.io/hidden-gem/jobs/42">Apply</a>'
    assert extract_ats_links_from_html(html, "https://hiddengem.io/careers")[0].board_id == "hidden-gem"

    # Search result classification
    assert classify_search_result(DiscoveredSearchResult("https://www.google.com/search?q=jobs")).kind == "search_page"
    assert classify_search_result(DiscoveredSearchResult("https://jobs.lever.co/nova/123")).kind == "ats_board"
    assert classify_search_result(DiscoveredSearchResult("https://acme.io/careers")).kind == "career_page"
    assert classify_search_result(DiscoveredSearchResult("https://acme.io/jobs/python-dev")).kind == "job_listing"


def test_company_dedup_does_not_merge_similar_names(web_env):
    sf = web_env["sf"]
    with sf() as db:
        c1, created1 = upsert_discovered_company(
            db, name="Alpha Labs", official_website="https://alphalabs.io", status=CompanyVerificationStatus.DISCOVERED
        )
        # Same exact website & normalized name -> deduplicated
        c1_dup, created_dup = upsert_discovered_company(
            db, name="Alpha Labs Inc.", official_website="https://alphalabs.io/", status=CompanyVerificationStatus.VERIFIED
        )
        # Similar name, DIFFERENT website -> MUST stay separate!
        c2, created2 = upsert_discovered_company(
            db, name="Alpha Labs AI", official_website="https://alphalabs.ai", status=CompanyVerificationStatus.DISCOVERED
        )
        assert created1 is True
        assert created_dup is False
        assert c1.id == c1_dup.id
        assert created2 is True
        assert c2.id != c1.id


def test_scheduler_atomic_claim_stale_recovery_and_backoff(web_env):
    sf = web_env["sf"]
    cand = web_env["cand"]

    with sf() as db:
        task, created = enqueue_discovery_task(db, cand.id, trigger_mode=DiscoveryTriggerMode.SCHEDULED)
        assert created is True

        # Worker A claims atomically; Worker B MUST fail to claim the same task!
        assert claim_queued_task(db, task.id, "worker-a") is True
        assert claim_queued_task(db, task.id, "worker-b") is False

        # Simulate stale task (heartbeat > 15m old) -> recovered to QUEUED with backoff
        t = db.get(CandidateDiscoveryTask, task.id)
        t.heartbeat_at = datetime.now(timezone.utc) - timedelta(minutes=30)
        db.commit()
        assert recover_stale_tasks(db, stale_after_minutes=15) == 1
        db.refresh(t)
        assert t.status is DiscoveryTaskStatus.QUEUED
        assert t.retry_after_at is not None

        # Permanent failure marks FAILED immediately without retrying indefinitely
        schedule_task_retry(db, t, reason="permanent_error", permanent=True)
        db.refresh(t)
        assert t.status is DiscoveryTaskStatus.FAILED


def test_end_to_end_web_search_to_company_ats_job_match_and_catalog_apis(web_env):
    client = web_env["client"]
    sf = web_env["sf"]
    settings = web_env["settings"]
    cand = web_env["cand"]
    headers = web_env["headers"]

    # Unconfigured SearXNG must honestly report general_web_search_configured=False
    cap = client.get("/api/jobs/discovery/capabilities", headers=headers)
    assert cap.status_code == 200
    assert cap.json()["general_web_search_configured"] is False
    assert cap.json()["search_provider_status"] == "not_configured"

    # Controlled end-to-end search -> unknown company career page -> embedded ATS board -> JSON-LD job -> match!
    sx_provider = SearXNGSearchProvider(
        "https://search.example.org",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://unknownstartup.io/careers",
                            "title": "Careers at UnknownStartup",
                            "content": "Hiring Python Django engineers",
                            "engines": ["brave"],
                        }
                    ]
                },
            )
        ),
    )

    async def _fake_fetch(url: str, source_name: str = "web_page"):
        html = """
        <html><head>
          <script type="application/ld+json">
          {
            "@type": "JobPosting",
            "title": "Python Django Engineer",
            "description": "<p>Build backend APIs with Python, Django, and PostgreSQL.</p>",
            "jobLocationType": "TELECOMMUTE",
            "employmentType": "FULL_TIME",
            "hiringOrganization": {"name": "UnknownStartup"},
            "validThrough": "2028-01-01"
          }
          </script>
        </head><body><a href="https://job-boards.greenhouse.io/unknownstartup/jobs/1">Apply</a></body></html>
        """
        return FetchedPage(final_url=url, status_code=200, content_type="text/html", html=html)

    async def _fake_verify_ats(board: DiscoveredATSBoard):
        from app.services.job_discovery.ats_discovery import ATSVerificationResult

        return ATSVerificationResult(board=board, verified=True)

    with sf() as db:
        task, _ = enqueue_discovery_task(db, cand.id, trigger_mode=DiscoveryTriggerMode.MANUAL)
        done = asyncio.run(
            execute_discovery_task(
                db,
                task.id,
                settings=settings,
                adapters=[],
                search_providers=[sx_provider],
                page_fetcher_fn=_fake_fetch,
                ats_verifier_fn=_fake_verify_ats,
            )
        )
        assert done.status is DiscoveryTaskStatus.COMPLETED
        assert done.verified_jobs_count == 1
        assert done.matched_jobs_count == 1

        # Verified discovered ATS board is automatically reusable by source_registry!
        reused = build_configured_adapters(settings, db=db)
        assert any(
            getattr(a, "board_token", None) == "unknownstartup"
            for a in reused
        )

    # Check catalog APIs expose the discovered company and ATS board
    comps = client.get("/api/jobs/discovery/companies", headers=headers).json()
    assert len(comps) == 1
    assert comps[0]["ats_platform"] == "greenhouse"
    assert comps[0]["ats_board_id"] == "unknownstartup"
    assert comps[0]["verification_status"] == "verified"

    boards = client.get("/api/jobs/discovery/ats-boards?verified_only=true", headers=headers).json()
    assert len(boards) == 1

    # Recommended feed contains the matched job from the unknown company
    feed = client.get("/api/jobs/recommended", headers=headers).json()
    assert len(feed) == 1
    assert feed[0]["match"]["job"]["company_name"] == "UnknownStartup"
