from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, event, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

from app.db.base import Base
from app.models import (
    DiscoveryRun,
    DiscoveryRunStatus,
    EmploymentType,
    Job,
    JobStatus,
    WorkMode,
)
from app.schemas.job import NormalizedJobRecord
from app.services.job_discovery.adapter import (
    DiscoveryPage,
    DiscoveryQuery,
    JobSourceAdapter,
)
from app.services.job_discovery.deduplication import (
    JobFingerprint,
    find_duplicate_job,
)
from app.services.job_discovery.normalization import (
    canonical_company_key,
    normalize_employment_type,
    normalize_location,
    normalize_salary,
    normalize_skills,
    normalize_title,
    normalize_url,
    normalize_work_mode,
)


@pytest.fixture()
def job_session():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def test_normalized_job_schema_validation_and_optional_fields():
    minimal = NormalizedJobRecord(
        title="Backend Engineer",
        company_name="Acme Corp",
        source_name="PublicFeed",
    )
    assert minimal.source_name == "publicfeed"
    assert minimal.work_mode is WorkMode.UNKNOWN
    assert minimal.employment_type is EmploymentType.UNKNOWN
    assert minimal.required_skills == []
    assert minimal.location is None
    assert minimal.external_job_id is None

    # Invalid work mode / employment type rejected
    with pytest.raises(ValidationError):
        NormalizedJobRecord(
            title="Engineer",
            company_name="Acme",
            source_name="feed",
            work_mode="telepathy",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        NormalizedJobRecord(
            title="Engineer",
            company_name="Acme",
            source_name="feed",
            employment_type="volunteer_forever",  # type: ignore[arg-type]
        )

    # Invalid ranges and URL scheme rejected
    with pytest.raises(ValidationError):
        NormalizedJobRecord(
            title="Engineer",
            company_name="Acme",
            source_name="feed",
            experience_min=5,
            experience_max=2,
        )
    with pytest.raises(ValidationError):
        NormalizedJobRecord(
            title="Engineer",
            company_name="Acme",
            source_name="feed",
            salary_min=Decimal("150000"),
            salary_max=Decimal("100000"),
        )
    with pytest.raises(ValidationError):
        NormalizedJobRecord(
            title="Engineer",
            company_name="Acme",
            source_name="feed",
            original_url="javascript:alert(1)",
        )

    now = datetime.now(timezone.utc)
    with pytest.raises(ValidationError):
        NormalizedJobRecord(
            title="Engineer",
            company_name="Acme",
            source_name="feed",
            published_at=now,
            expires_at=now.replace(year=now.year - 1),
        )


def test_normalization_utilities_and_url_safety():
    assert normalize_title("  Senior\u200b   Backend\tEngineer  ") == "Senior Backend Engineer"
    assert canonical_company_key("Acme Systems, Inc.") == "acme systems"
    assert normalize_location("  Austin ,  TX ") == "Austin, TX"
    assert normalize_work_mode("Fully Remote") is WorkMode.REMOTE
    assert normalize_work_mode("Hybrid (2 days/wk)") is WorkMode.HYBRID
    assert normalize_work_mode("On-Site") is WorkMode.ONSITE
    assert normalize_work_mode("Flexible") is WorkMode.UNKNOWN
    assert normalize_employment_type("Full-Time") is EmploymentType.FULL_TIME
    assert normalize_employment_type("Contractor") is EmploymentType.CONTRACT
    assert normalize_employment_type("Intern") is EmploymentType.INTERNSHIP
    assert normalize_employment_type("Misc") is EmploymentType.UNKNOWN
    assert normalize_skills([" Python ", "python", "FastAPI", "", "SQL"]) == [
        "Python",
        "FastAPI",
        "SQL",
    ]

    # URL normalization strips tracking params, fragments, default port, trailing slash.
    u1 = normalize_url(
        "HTTPS://Careers.Example.COM:443/jobs/42/?utm_source=x&gh_jid=99&fbclid=abc#apply"
    )
    u2 = normalize_url("https://careers.example.com/jobs/42?gh_jid=99&utm_medium=email")
    assert u1 == u2 == "https://careers.example.com/jobs/42?gh_jid=99"

    # SSRF / unsafe URL schemes rejected.
    for bad_url in (
        "file:///etc/passwd",
        "ftp://example.com/job",
        "https://user:pass@example.com/job",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.1/internal",
        "http://localhost:8000/health",
    ):
        with pytest.raises(ValueError):
            normalize_url(bad_url)


def test_salary_normalization_and_validation():
    sal = normalize_salary("120,000", 160000, "$")
    assert sal.salary_min == Decimal("120000.00")
    assert sal.salary_max == Decimal("160000.00")
    assert sal.currency == "USD"

    inr = normalize_salary(1500000, 2200000, "₹")
    assert inr.currency == "INR"

    with pytest.raises(ValueError):
        normalize_salary(200000, 100000, "USD")
    with pytest.raises(ValueError):
        normalize_salary(-10, 100, "USD")
    with pytest.raises(ValueError):
        normalize_salary(100, 200, "INVALID")


def test_deduplication_conservative_rules():
    existing = [
        JobFingerprint(
            job_id="j1",
            source_name="source_a",
            external_job_id="ext-100",
            canonical_url="https://jobs.acme.com/100",
            title="Backend Engineer",
            company_name="Acme Inc.",
            location="Austin, TX",
            work_mode=WorkMode.REMOTE,
            employment_type=EmploymentType.FULL_TIME,
            description="Build FastAPI microservices and PostgreSQL pipelines.",
        ),
        JobFingerprint(
            job_id="j2",
            source_name="source_a",
            external_job_id=None,
            canonical_url=None,
            title="Backend Engineer",
            company_name="Acme Inc.",
            location="Austin, TX",
            work_mode=WorkMode.REMOTE,
            employment_type=EmploymentType.FULL_TIME,
            description="Build internal billing APIs using Python.",
        ),
    ]

    # 1. Exact duplicate by source + external_job_id
    r_ext = find_duplicate_job(
        JobFingerprint(
            source_name="source_a",
            external_job_id="ext-100",
            title="Backend Engineer (Updated)",
            company_name="Acme Inc.",
        ),
        existing,
    )
    assert r_ext.is_duplicate is True
    assert r_ext.reason == "source_external_id"
    assert r_ext.matched_job_id == "j1"

    # 2. Same external_job_id from DIFFERENT source -> NOT duplicate
    r_diff_source = find_duplicate_job(
        JobFingerprint(
            source_name="source_b",
            external_job_id="ext-100",
            canonical_url="https://jobs.acme.com/100?utm_source=source_b",
            title="Backend Engineer",
            company_name="Acme Inc.",
        ),
        existing,
    )
    assert r_diff_source.is_duplicate is False
    assert r_diff_source.cross_source_url_match_ids == ["j1"]

    # 3. Same canonical URL with tracking params on same source (no external ID) -> duplicate
    r_url = find_duplicate_job(
        JobFingerprint(
            source_name="source_a",
            canonical_url="https://jobs.acme.com/100/?utm_campaign=spring",
            title="Backend Engineer",
            company_name="Acme Inc.",
        ),
        existing,
    )
    assert r_url.is_duplicate is True
    assert r_url.reason == "source_canonical_url"
    assert r_url.matched_job_id == "j1"

    # 4. Missing external IDs, identical normalized fields + description -> conservative duplicate
    r_exact_fields = find_duplicate_job(
        JobFingerprint(
            source_name="source_a",
            title="  Backend   Engineer ",
            company_name="Acme, Inc",
            location="Austin , TX",
            work_mode=WorkMode.REMOTE,
            employment_type=EmploymentType.FULL_TIME,
            description="Build internal  billing APIs using Python.",
        ),
        existing,
    )
    assert r_exact_fields.is_duplicate is True
    assert r_exact_fields.reason == "conservative_fields"
    assert r_exact_fields.matched_job_id == "j2"

    # 5. Similar title, same company/location, DIFFERENT description -> NOT duplicate
    r_diff_desc = find_duplicate_job(
        JobFingerprint(
            source_name="source_a",
            title="Backend Engineer",
            company_name="Acme Inc.",
            location="Austin, TX",
            work_mode=WorkMode.REMOTE,
            employment_type=EmploymentType.FULL_TIME,
            description="Build search ranking and indexing services in Go.",
        ),
        existing,
    )
    assert r_diff_desc.is_duplicate is False

    # 6. Same title/company/location, MISSING description -> must NOT auto-merge
    r_no_desc = find_duplicate_job(
        JobFingerprint(
            source_name="source_a",
            title="Backend Engineer",
            company_name="Acme Inc.",
            location="Austin, TX",
            work_mode=WorkMode.REMOTE,
            employment_type=EmploymentType.FULL_TIME,
            description=None,
        ),
        existing,
    )
    assert r_no_desc.is_duplicate is False


def test_adapter_interface_contract_is_abstract():
    with pytest.raises(TypeError):
        JobSourceAdapter()  # type: ignore[abstract]

    class _ContractCheckAdapter(JobSourceAdapter):
        source_name = "contract_check"

        async def fetch_page(self, query: DiscoveryQuery) -> DiscoveryPage:
            return DiscoveryPage(source_name=self.source_name)

        def normalize_record(self, raw_record: Mapping[str, Any]) -> NormalizedJobRecord:
            return NormalizedJobRecord(
                title=str(raw_record["title"]),
                company_name=str(raw_record["company"]),
                source_name=self.source_name,
            )

    adapter = _ContractCheckAdapter()
    rec = adapter.normalize_record({"title": "API Engineer", "company": "TestCo"})
    assert rec.source_name == "contract_check"
    assert adapter.default_timeout_seconds == 15.0

    with pytest.raises(ValidationError):
        DiscoveryQuery(page_size=500)


def test_job_and_discovery_run_models_pg_ddl_and_constraints(job_session: Session):
    pg_dialect = postgresql.dialect()
    jobs_ddl = str(CreateTable(Job.__table__).compile(dialect=pg_dialect))
    runs_ddl = str(CreateTable(DiscoveryRun.__table__).compile(dialect=pg_dialect))
    assert "JSONB" in jobs_ddl
    assert "NUMERIC(14, 2)" in jobs_ddl
    assert "TIMESTAMP WITH TIME ZONE" in jobs_ddl
    assert "ck_jobs_salary_range_valid" in jobs_ddl
    assert "ck_discovery_runs_fetched_count_non_negative" in runs_ddl

    j1 = Job(
        title="Backend Engineer",
        company_name="Acme",
        source_name="source_a",
        external_job_id="123",
        required_skills=["Python", "PostgreSQL"],
        salary_min=Decimal("100000.00"),
        salary_max=Decimal("140000.00"),
        salary_currency="USD",
    )
    # Same external_job_id from DIFFERENT source succeeds
    j2 = Job(
        title="Backend Engineer",
        company_name="Acme",
        source_name="source_b",
        external_job_id="123",
    )
    # Multiple NULL external_job_id from same source succeed
    j3 = Job(title="Opening A", company_name="Acme", source_name="source_a")
    j4 = Job(title="Opening B", company_name="Acme", source_name="source_a")
    run = DiscoveryRun(source_name="source_a", status=DiscoveryRunStatus.RUNNING)
    job_session.add_all([j1, j2, j3, j4, run])
    job_session.commit()

    assert j1.status is JobStatus.ACTIVE
    assert run.fetched_count == 0

    # Duplicate (source_name, external_job_id) when non-null is rejected & rolls back cleanly
    job_session.add(
        Job(
            title="Duplicate",
            company_name="Acme",
            source_name="source_a",
            external_job_id="123",
        )
    )
    with pytest.raises(IntegrityError):
        job_session.commit()
    job_session.rollback()

    # Invalid salary range rejected by DB CHECK constraint
    job_session.add(
        Job(
            title="Bad Salary",
            company_name="Acme",
            source_name="source_a",
            salary_min=Decimal("200.00"),
            salary_max=Decimal("100.00"),
        )
    )
    with pytest.raises(IntegrityError):
        job_session.commit()
    job_session.rollback()

    # Existing valid rows remain intact after rollbacks
    assert len(job_session.scalars(select(Job)).all()) == 4
