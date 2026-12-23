from __future__ import annotations

import asyncio
import socket
from decimal import Decimal
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.models import DiscoveryRun, DiscoveryRunStatus, EmploymentType, Job, WorkMode
from app.services.job_discovery.adapter import (
    DiscoveryQuery,
    SourceParseError,
    SourceRateLimitedError,
    SourceTimeoutError,
    SourceUnavailableError,
)
from app.services.job_discovery.http_client import (
    SecureAsyncHTTPClient,
    UnsafeRequestURLError,
    resolve_and_validate_host,
)
from app.services.job_discovery.ingestion import ingest_jobs_from_adapter
from app.services.job_discovery.search_config import (
    DEFAULT_SEARCH_PRESETS,
    build_discovery_query,
)
from app.services.job_discovery.sources.jobicy import JobicySourceAdapter
from tests.auth_helpers import create_user_and_headers, make_test_settings


def _jobicy_item(
    job_id: int = 1001,
    title: str = "Senior Python &amp; Django Developer",
    company: str = "Acme Cloud",
    geo: str = "India, Anywhere",
    salary_min: int | None = 120000,
    salary_max: int | None = 160000,
    currency: str | None = "USD",
    description: str = "<p>Build <b>FastAPI</b> and PostgreSQL APIs.</p>",
) -> dict:
    return {
        "id": job_id,
        "url": f"https://jobicy.com/jobs/{job_id}-python-developer",
        "jobTitle": title,
        "companyName": company,
        "jobGeo": geo,
        "jobType": ["Full-Time"],
        "jobIndustry": ["Software Engineering", "Python"],
        "pubDate": "2026-12-22T10:00:00+00:00",
        "expiryDate": "2027-01-22T23:59:59+00:00",
        "salaryMin": salary_min,
        "salaryMax": salary_max,
        "salaryCurrency": currency,
        "jobDescription": description,
    }


def _mock_json_transport(handler):
    return httpx.MockTransport(handler)


@pytest.fixture()
def db_env():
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
    sf = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    settings = make_test_settings(environment="test")

    def _override_db():
        db = sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: settings

    with sf() as db:
        _, headers = create_user_and_headers(db, settings, email="jobs-test@example.com")
        db.commit()

    with TestClient(app) as client:
        yield {"client": client, "sf": sf, "settings": settings, "headers": headers}

    app.dependency_overrides.clear()
    engine.dispose()


def test_http_client_blocks_unsafe_urls_redirects_and_private_dns():
    # Invalid scheme, embedded credentials, untrusted host
    transport = _mock_json_transport(lambda req: httpx.Response(200, json={"jobs": []}))
    client = SecureAsyncHTTPClient(
        source_name="jobicy",
        allowed_hosts=frozenset({"jobicy.com"}),
        transport=transport,
    )
    for bad in (
        "http://jobicy.com/api/jobs",
        "https://user:pass@jobicy.com/api/jobs",
        "https://evil.example.com/api/jobs",
    ):
        with pytest.raises(UnsafeRequestURLError):
            asyncio.run(client.get_json(bad))

    # Redirect to untrusted host must be rejected
    redirect_transport = _mock_json_transport(
        lambda req: httpx.Response(
            302,
            headers={"location": "https://evil.example.com/steal"},
        )
    )
    redirect_client = SecureAsyncHTTPClient(
        source_name="jobicy",
        allowed_hosts=frozenset({"jobicy.com"}),
        transport=redirect_transport,
    )
    with pytest.raises(UnsafeRequestURLError):
        asyncio.run(redirect_client.get_json("https://jobicy.com/api/jobs"))

    # DNS resolution to private / loopback / link-local IPs must be rejected
    for private_ip in ("127.0.0.1", "10.0.0.5", "169.254.169.254"):
        fake_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (private_ip, 443))]
        with patch("app.services.job_discovery.http_client.socket.getaddrinfo", return_value=fake_addr):
            with pytest.raises(UnsafeRequestURLError):
                asyncio.run(
                    resolve_and_validate_host("jobicy.com", 443, source_name="jobicy")
                )


def test_http_client_error_handling_and_limits():
    def _run(handler, max_bytes=1024):
        client = SecureAsyncHTTPClient(
            source_name="jobicy",
            allowed_hosts=frozenset({"jobicy.com"}),
            max_response_bytes=max_bytes,
            transport=_mock_json_transport(handler),
        )
        return asyncio.run(client.get_json("https://jobicy.com/api/jobs"))

    # HTTP 429 with Retry-After
    with pytest.raises(SourceRateLimitedError, match="30s"):
        _run(lambda req: httpx.Response(429, headers={"Retry-After": "30"}))

    # HTTP 500
    with pytest.raises(SourceUnavailableError):
        _run(lambda req: httpx.Response(500))

    # Timeout
    def _timeout(_req):
        raise httpx.ReadTimeout("timed out")

    with pytest.raises(SourceTimeoutError):
        _run(_timeout)

    # Connection error
    def _conn_err(_req):
        raise httpx.ConnectError("refused")

    with pytest.raises(SourceUnavailableError):
        _run(_conn_err)

    # Unexpected content type
    with pytest.raises(SourceParseError, match="content type"):
        _run(
            lambda req: httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text="<html>nope</html>",
            )
        )

    # Malformed JSON
    with pytest.raises(SourceParseError, match="malformed JSON"):
        _run(
            lambda req: httpx.Response(
                200,
                headers={"content-type": "application/json"},
                content=b"{not valid json",
            )
        )

    # Oversized response (streamed check)
    with pytest.raises(SourceParseError, match="maximum allowed size"):
        _run(
            lambda req: httpx.Response(
                200,
                headers={"content-type": "application/json"},
                content=b'{"jobs": "' + b"x" * 2048 + b'"}',
            ),
            max_bytes=512,
        )


def test_jobicy_adapter_success_empty_invalid_and_partial():
    # Successful normalization
    ok_adapter = JobicySourceAdapter(
        transport=_mock_json_transport(
            lambda req: httpx.Response(
                200,
                json={"jobs": [_jobicy_item()], "hasMore": False, "nextCursor": None},
            )
        )
    )
    page = asyncio.run(ok_adapter.fetch_page(DiscoveryQuery(keywords="python")))
    assert page.raw_count == 1
    assert page.failed_count == 0
    rec = page.records[0]
    assert rec.title == "Senior Python & Django Developer"
    assert rec.work_mode is WorkMode.REMOTE
    assert rec.employment_type is EmploymentType.FULL_TIME
    assert rec.salary_min == Decimal("120000.00")
    assert rec.salary_currency == "USD"
    assert rec.description == "Build FastAPI and PostgreSQL APIs."

    # Empty response
    empty_adapter = JobicySourceAdapter(
        transport=_mock_json_transport(
            lambda req: httpx.Response(200, json={"jobs": [], "hasMore": False})
        )
    )
    empty_page = asyncio.run(empty_adapter.fetch_page(DiscoveryQuery(keywords="python")))
    assert empty_page.records == []
    assert empty_page.raw_count == 0

    # Invalid top-level JSON structure
    bad_root_adapter = JobicySourceAdapter(
        transport=_mock_json_transport(lambda req: httpx.Response(200, json=["not-a-dict"]))
    )
    with pytest.raises(SourceParseError):
        asyncio.run(bad_root_adapter.fetch_page(DiscoveryQuery()))

    bad_jobs_adapter = JobicySourceAdapter(
        transport=_mock_json_transport(
            lambda req: httpx.Response(200, json={"jobs": "should-be-list"})
        )
    )
    with pytest.raises(SourceParseError):
        asyncio.run(bad_jobs_adapter.fetch_page(DiscoveryQuery()))


def test_ingestion_multipage_idempotency_updates_and_partial(db_env):
    sf = db_env["sf"]

    def _paginated_handler(req: httpx.Request) -> httpx.Response:
        cursor = req.url.params.get("cursor")
        if cursor is None:
            return httpx.Response(
                200,
                json={
                    "jobs": [_jobicy_item(1, "Python Dev"), {"bad": "missing title"}],
                    "hasMore": True,
                    "nextCursor": "cursor-page-2",
                },
            )
        return httpx.Response(
            200,
            json={
                "jobs": [_jobicy_item(2, "Django Dev")],
                "hasMore": False,
                "nextCursor": None,
            },
        )

    adapter = JobicySourceAdapter(transport=_mock_json_transport(_paginated_handler))
    with sf() as db:
        run1 = asyncio.run(
            ingest_jobs_from_adapter(
                db,
                adapter,
                DiscoveryQuery(keywords="python", page_size=2),
                max_pages=2,
            )
        )
    assert run1.status is DiscoveryRunStatus.PARTIAL
    assert run1.fetched_count == 3
    assert run1.inserted_count == 2
    assert run1.failed_count == 1
    assert run1.duplicate_count == 0
    assert run1.error_summary is not None

    # Repeat ingestion with job 1 missing salary -> MUST NOT erase existing salary!
    # Also job 2 gets updated title -> counted as duplicate + updated.
    def _repeat_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "jobs": [
                    _jobicy_item(1, "Python Dev", salary_min=None, salary_max=None, currency=None),
                    _jobicy_item(2, "Senior Django Dev"),
                ],
                "hasMore": False,
                "nextCursor": None,
            },
        )

    repeat_adapter = JobicySourceAdapter(transport=_mock_json_transport(_repeat_handler))
    with sf() as db:
        run2 = asyncio.run(
            ingest_jobs_from_adapter(db, repeat_adapter, DiscoveryQuery(keywords="python"))
        )
    assert run2.status is DiscoveryRunStatus.COMPLETED
    assert run2.inserted_count == 0
    assert run2.duplicate_count == 2
    assert run2.updated_count == 1

    with sf() as db:
        jobs = {j.external_job_id: j for j in db.scalars(select(Job)).all()}
        assert len(jobs) == 2
        assert jobs["1"].salary_min == Decimal("120000.00")  # preserved!
        assert jobs["1"].salary_currency == "USD"  # preserved!
        assert jobs["2"].title == "Senior Django Dev"  # updated!


def test_ingestion_failed_run_not_marked_completed(db_env):
    sf = db_env["sf"]
    failing_adapter = JobicySourceAdapter(
        transport=_mock_json_transport(lambda req: httpx.Response(500))
    )
    with sf() as db:
        run = asyncio.run(
            ingest_jobs_from_adapter(db, failing_adapter, DiscoveryQuery(keywords="python"))
        )
    assert run.status is DiscoveryRunStatus.FAILED
    assert run.failed_count == 1
    assert run.inserted_count == 0
    assert run.error_summary is not None
    assert "SourceUnavailableError" in run.error_summary


def test_jobs_api_auth_production_gate_and_pagination(db_env):
    client = db_env["client"]
    headers = db_env["headers"]

    # Unauthenticated -> 401
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/jobs/discovery/runs").status_code == 401
    assert client.post("/api/jobs/discovery/run", json={}).status_code == 401

    # Seed one job and one run directly
    with db_env["sf"]() as db:
        db.add(
            Job(
                title="Flutter Developer",
                company_name="MobileCo",
                source_name="jobicy",
                external_job_id="m-1",
                work_mode=WorkMode.REMOTE,
            )
        )
        db.add(DiscoveryRun(source_name="jobicy", status=DiscoveryRunStatus.COMPLETED))
        db.commit()

    jobs = client.get("/api/jobs", headers=headers, params={"limit": 10, "offset": 0})
    assert jobs.status_code == 200
    assert len(jobs.json()) == 1
    assert jobs.json()[0]["title"] == "Flutter Developer"

    runs = client.get("/api/jobs/discovery/runs", headers=headers)
    assert runs.status_code == 200
    assert len(runs.json()) == 1

    # Production environment fails closed on manual discovery trigger -> 403
    prod_settings = make_test_settings(
        environment="production",
        debug=False,
        cors_origins=["https://app.example.com"],
        database_url="postgresql://u:p@host/db?sslmode=require",
    )
    app.dependency_overrides[get_settings] = lambda: prod_settings
    try:
        prod_resp = client.post(
            "/api/jobs/discovery/run",
            headers=headers,
            json={"keywords": "python"},
        )
        assert prod_resp.status_code == 403
    finally:
        app.dependency_overrides[get_settings] = lambda: db_env["settings"]

    # Verify search presets produce valid queries
    for preset in DEFAULT_SEARCH_PRESETS:
        q = build_discovery_query(preset)
        assert q.keywords == preset.tag
        assert q.page_size == 50
