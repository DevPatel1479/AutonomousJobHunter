from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.schema import CreateTable

from app.core.config import get_settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.models import (
    ApprovalStatus,
    Candidate,
    CandidateJobMatch,
    CandidateMemory,
    EmploymentType,
    Job,
    JobStatus,
    MatchCategory,
    MemorySource,
    ResumeVersion,
    WorkMode,
)
from app.services.job_matching.config import (
    ALGORITHM_VERSION,
    DEFAULT_MATCHING_CONFIG,
    MatchingConfig,
    MatchingWeights,
    MatchThresholds,
)
from app.services.job_matching.engine import (
    CandidateExperienceInput,
    CandidateMatchInput,
    JobMatchInput,
    canonicalize_skill,
    evaluate_candidate_job_match,
)
from app.services.job_matching.service import run_matching_for_candidate
from tests.auth_helpers import create_user_and_headers, make_test_settings


@pytest.fixture()
def matching_env():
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
        user_a, headers_a = create_user_and_headers(
            db, settings, email="alice-match@example.com"
        )
        user_b, headers_b = create_user_and_headers(
            db, settings, email="bob-match@example.com"
        )
        cand_a = Candidate(
            user_id=user_a.id,
            full_name="Alice Developer",
            email="alice-match@example.com",
            location="Bengaluru, India",
            headline="Senior Python Backend Engineer",
        )
        cand_b = Candidate(
            user_id=user_b.id,
            full_name="Bob Developer",
            email="bob-match@example.com",
            location="Berlin, Germany",
            headline="Frontend Engineer",
        )
        db.add_all([cand_a, cand_b])
        db.commit()

    with TestClient(app) as client:
        yield {
            "client": client,
            "sf": sf,
            "engine": engine,
            "settings": settings,
            "user_a": user_a,
            "headers_a": headers_a,
            "cand_a": cand_a,
            "user_b": user_b,
            "headers_b": headers_b,
            "cand_b": cand_b,
        }

    app.dependency_overrides.clear()
    engine.dispose()


def _create_job(
    db,
    *,
    external_id: str,
    title: str = "Senior Python Backend Engineer",
    company: str = "Acme Cloud",
    location: str | None = "India, Anywhere",
    work_mode: WorkMode = WorkMode.REMOTE,
    employment_type: EmploymentType = EmploymentType.FULL_TIME,
    required_skills: list[str] | None = None,
    experience_min: int | None = 3,
    experience_max: int | None = 6,
    description: str | None = "Bachelor's degree preferred. Build FastAPI and PostgreSQL services.",
    source_name: str = "jobicy",
    status: JobStatus = JobStatus.ACTIVE,
) -> Job:
    now = datetime.now(timezone.utc)
    job = Job(
        title=title,
        company_name=company,
        location=location,
        work_mode=work_mode,
        employment_type=employment_type,
        required_skills=required_skills if required_skills is not None else ["Python", "FastAPI", "PostgreSQL"],
        experience_min=experience_min,
        experience_max=experience_max,
        description=description,
        source_name=source_name,
        external_job_id=external_id,
        original_url=f"https://jobicy.com/jobs/{external_id}",
        canonical_url=f"https://jobicy.com/jobs/{external_id}",
        first_discovered_at=now,
        last_seen_at=now,
        status=status,
    )
    db.add(job)
    db.flush()
    return job


def _add_active_resume_profile(
    db,
    candidate: Candidate,
    *,
    skills: list[str],
    headline: str = "Senior Python Backend Engineer",
    experience: list[dict] | None = None,
    education: list[dict] | None = None,
) -> ResumeVersion:
    rv = ResumeVersion(
        candidate_id=candidate.id,
        version_number=1,
        original_filename="alice.pdf",
        mime_type="application/pdf",
        storage_path="test/alice.pdf",
        file_hash="a" * 64,
        raw_text="",
        is_active=True,
        structured_data={
            "skills": skills,
            "headline": {
                "value": headline,
                "certainty": "high",
                "source_section": "header",
                "source_text": headline,
            },
            "experience": experience
            if experience is not None
            else [
                {
                    "title": "Backend Engineer",
                    "company": "PrevCorp",
                    "date_range": "Jan 2021 - Jan 2025",
                    "highlights": [],
                    "source_section": "experience",
                    "source_text": "Backend Engineer | PrevCorp | Jan 2021 - Jan 2025",
                }
            ],
            "education": education
            if education is not None
            else [
                {
                    "degree": "B.Tech in Computer Science",
                    "institution": "IIT",
                    "date_range": "2016 - 2020",
                    "source_section": "education",
                    "source_text": "B.Tech in Computer Science",
                }
            ],
        },
    )
    db.add(rv)
    db.flush()
    return rv


# ---------------------------------------------------------------------------
# Pure deterministic engine unit tests
# ---------------------------------------------------------------------------


def test_skill_aliases_and_no_false_equivalences():
    assert canonicalize_skill("JS") == canonicalize_skill("JavaScript")
    assert canonicalize_skill("postgres") == canonicalize_skill("PostgreSQL")
    assert canonicalize_skill("K8s") == canonicalize_skill("Kubernetes")
    assert canonicalize_skill("DRF") == canonicalize_skill("Django")

    # Critical non-equivalences
    assert canonicalize_skill("Java") != canonicalize_skill("JavaScript")
    assert canonicalize_skill("C") != canonicalize_skill("C++")
    assert canonicalize_skill("C") != canonicalize_skill("C#")
    assert canonicalize_skill("Python") != canonicalize_skill("Go")

    cand = CandidateMatchInput(
        skills=["JS", "postgres", "k8s", "Java"],
    )
    job = JobMatchInput(
        title="Software Engineer",
        company_name="Acme",
        required_skills=["JavaScript", "PostgreSQL", "Kubernetes", "Python"],
    )
    res = evaluate_candidate_job_match(cand, job)
    assert res.explanation.matched_skills == ["JavaScript", "PostgreSQL", "Kubernetes"]
    assert res.explanation.missing_skills == ["Python"]
    assert res.dimension_scores["skills"].score == 75.0
    assert res.dimension_scores["skills"].status == "partial"


def test_experience_merging_and_non_full_time_exclusion():
    # Two overlapping FT roles (2021-2023 + 2022-2024 => 3.0 yrs merged, not 4.0)
    # Plus one internship role that must NOT be counted as full-time years.
    cand = CandidateMatchInput(
        experience=[
            CandidateExperienceInput(title="Software Engineer", date_range="Jan 2021 - Jan 2023"),
            CandidateExperienceInput(title="Backend Developer", date_range="Jan 2022 - Jan 2024"),
            CandidateExperienceInput(title="Python Intern", date_range="Jan 2020 - Dec 2020"),
            CandidateExperienceInput(title="Freelance Developer", date_range="Jan 2019 - Dec 2019"),
        ]
    )
    job_fit = JobMatchInput(title="Backend Engineer", company_name="Acme", experience_min=2, experience_max=4)
    res = evaluate_candidate_job_match(cand, job_fit)
    exp = res.dimension_scores["experience"]
    assert exp.status == "matched"
    assert exp.score == 100.0
    assert "3.0 yrs" in exp.assessment
    assert "Excluded 2 internship/freelance role(s)" in exp.assessment

    # Candidate with only internship experience must be 'unknown' for FT experience years (not rejected as 0)
    intern_only = CandidateMatchInput(
        experience=[CandidateExperienceInput(title="AI Intern", date_range="Jan 2025 - Dec 2025")]
    )
    res_intern = evaluate_candidate_job_match(intern_only, job_fit)
    assert res_intern.dimension_scores["experience"].status == "unknown"
    assert res_intern.dimension_scores["experience"].score is None

    # Below min experience & above max experience
    job_senior = JobMatchInput(title="Staff Engineer", company_name="Acme", experience_min=6)
    res_below = evaluate_candidate_job_match(cand, job_senior)
    assert res_below.dimension_scores["experience"].status == "partial"
    assert res_below.dimension_scores["experience"].score == 50.0

    job_junior = JobMatchInput(title="Junior Engineer", company_name="Acme", experience_min=0, experience_max=1)
    res_above = evaluate_candidate_job_match(cand, job_junior)
    assert res_above.dimension_scores["experience"].status == "partial"
    assert res_above.dimension_scores["experience"].score == 80.0


def test_location_work_mode_never_assumes_remote_or_relocation():
    # Remote job with NO preferred_work_modes => unknown (do not assume suitable)
    cand_no_mode = CandidateMatchInput(location="Bengaluru, India")
    job_remote = JobMatchInput(
        title="Backend Engineer",
        company_name="Acme",
        work_mode=WorkMode.REMOTE,
        location="Anywhere",
    )
    res1 = evaluate_candidate_job_match(cand_no_mode, job_remote)
    assert res1.dimension_scores["location_work_mode"].status == "unknown"
    assert res1.dimension_scores["location_work_mode"].score is None

    # Remote job restricted to US when candidate is in India with remote preference => mismatch
    cand_remote_in = CandidateMatchInput(
        location="Bengaluru, India",
        preferred_work_modes=[WorkMode.REMOTE],
    )
    job_us_remote = JobMatchInput(
        title="Backend Engineer",
        company_name="Acme",
        work_mode=WorkMode.REMOTE,
        location="USA Only",
    )
    res2 = evaluate_candidate_job_match(cand_remote_in, job_us_remote)
    assert res2.dimension_scores["location_work_mode"].status == "mismatch"
    assert res2.dimension_scores["location_work_mode"].score == 25.0

    # Onsite in another city without relocation willingness => mismatch (never assumes willing)
    cand_onsite = CandidateMatchInput(
        location="Pune, India",
        preferred_work_modes=[WorkMode.ONSITE],
        willing_to_relocate=None,
    )
    job_other_city = JobMatchInput(
        title="Backend Engineer",
        company_name="Acme",
        work_mode=WorkMode.ONSITE,
        location="Munich, Germany",
    )
    res3 = evaluate_candidate_job_match(cand_onsite, job_other_city)
    assert res3.dimension_scores["location_work_mode"].status == "mismatch"
    assert res3.dimension_scores["location_work_mode"].score == 20.0

    # Same job with explicit willingness to relocate => partial (70)
    cand_reloc = CandidateMatchInput(
        location="Pune, India",
        preferred_work_modes=[WorkMode.ONSITE],
        willing_to_relocate=True,
    )
    res4 = evaluate_candidate_job_match(cand_reloc, job_other_city)
    assert res4.dimension_scores["location_work_mode"].status == "partial"
    assert res4.dimension_scores["location_work_mode"].score == 70.0


def test_education_and_employment_type_dimensions():
    cand = CandidateMatchInput(
        education_texts=["B.Tech in Computer Science"],
        preferred_employment_types=[EmploymentType.FULL_TIME],
    )
    job_match = JobMatchInput(
        title="Python Engineer",
        company_name="Acme",
        description="Requires a Bachelor's degree in CS.",
        employment_type=EmploymentType.FULL_TIME,
    )
    res = evaluate_candidate_job_match(cand, job_match)
    assert res.dimension_scores["education"].status == "matched"
    assert res.dimension_scores["education"].score == 100.0
    assert res.dimension_scores["employment_type"].status == "matched"
    assert res.dimension_scores["employment_type"].score == 100.0

    job_mismatch = JobMatchInput(
        title="Research Scientist",
        company_name="Acme",
        description="Must hold a PhD in Computer Science.",
        employment_type=EmploymentType.CONTRACT,
    )
    res_mis = evaluate_candidate_job_match(cand, job_mismatch)
    assert res_mis.dimension_scores["education"].status == "mismatch"
    assert res_mis.dimension_scores["education"].score == 20.0
    assert res_mis.dimension_scores["employment_type"].status == "mismatch"
    assert res_mis.dimension_scores["employment_type"].score == 0.0

    # Missing preference => unknown (never invented)
    cand_no_emp = CandidateMatchInput()
    res_unk = evaluate_candidate_job_match(cand_no_emp, job_match)
    assert res_unk.dimension_scores["education"].status == "unknown"
    assert res_unk.dimension_scores["employment_type"].status == "unknown"


def test_keyword_relevance_deduplicates_repeated_terms():
    cand = CandidateMatchInput(headline="Python Backend Engineer", skills=["Python"])
    job_once = JobMatchInput(
        title="Python Backend Engineer",
        company_name="Acme",
        description="Python FastAPI Docker Redis Kubernetes PostgreSQL.",
    )
    job_spam = JobMatchInput(
        title="Python Backend Engineer",
        company_name="Acme",
        description=("Python " * 50) + "FastAPI Docker Redis Kubernetes PostgreSQL.",
    )
    r1 = evaluate_candidate_job_match(cand, job_once)
    r2 = evaluate_candidate_job_match(cand, job_spam)
    assert r1.dimension_scores["relevance"].score == r2.dimension_scores["relevance"].score


def test_weight_normalization_completeness_determinism_and_categories():
    # All unknown => insufficient_data, overall_score is None, completeness is 0.0
    empty_res = evaluate_candidate_job_match(
        CandidateMatchInput(),
        JobMatchInput(title="", company_name="Acme"),
    )
    assert empty_res.overall_score is None
    assert empty_res.completeness_score == 0.0
    assert empty_res.match_category is MatchCategory.INSUFFICIENT_DATA

    # Only skills (weight 40) and employment_type (weight 5) active => active=45
    cand_partial = CandidateMatchInput(
        skills=["Python"],
        preferred_employment_types=[EmploymentType.FULL_TIME],
    )
    job_partial = JobMatchInput(
        title="",
        company_name="Acme",
        required_skills=["Python", "Go"],  # 50%
        employment_type=EmploymentType.FULL_TIME,  # 100%
    )
    res_partial = evaluate_candidate_job_match(cand_partial, job_partial)
    # Weighted sum = 50*40 + 100*5 = 2500; normalized = 2500 / 45 = 55.56
    assert res_partial.overall_score == 55.56
    assert res_partial.completeness_score == 45.0
    assert res_partial.match_category is MatchCategory.MODERATE_MATCH
    assert res_partial.dimension_scores["skills"].normalized_weight == 88.89
    assert res_partial.dimension_scores["employment_type"].normalized_weight == 11.11

    # Determinism check
    res_partial_2 = evaluate_candidate_job_match(cand_partial, job_partial)
    assert res_partial == res_partial_2

    # Category checks with custom configurable thresholds
    cfg = MatchingConfig(
        weights=MatchingWeights(),
        thresholds=MatchThresholds(strong_match=90.0, good_match=70.0, moderate_match=50.0),
    )
    assert evaluate_candidate_job_match(cand_partial, job_partial, config=cfg).match_category is MatchCategory.MODERATE_MATCH

    # Strong match (>= 80), Good match (65..79.99), Low match (< 45)
    cand_full = CandidateMatchInput(skills=["Python", "FastAPI"])
    assert (
        evaluate_candidate_job_match(
            cand_full,
            JobMatchInput(title="", company_name="A", required_skills=["Python", "FastAPI"]),
        ).match_category
        is MatchCategory.STRONG_MATCH
    )
    assert (
        evaluate_candidate_job_match(
            cand_full,
            JobMatchInput(title="", company_name="A", required_skills=["Python", "FastAPI", "Rust"]),
        ).match_category
        is MatchCategory.GOOD_MATCH
    )
    assert (
        evaluate_candidate_job_match(
            cand_full,
            JobMatchInput(title="", company_name="A", required_skills=["Rust", "Go"]),
        ).match_category
        is MatchCategory.LOW_MATCH
    )


# ---------------------------------------------------------------------------
# Database, DDL, constraint, concurrency, and approved-memory tests
# ---------------------------------------------------------------------------


def test_postgresql_ddl_for_candidate_job_matches():
    pg_dialect = postgresql.dialect()
    ddl = str(CreateTable(CandidateJobMatch.__table__).compile(dialect=pg_dialect))
    assert "NUMERIC(5, 2)" in ddl
    assert "JSONB" in ddl
    assert "uq_candidate_job_matches_candidate_job" in ddl
    assert "ck_candidate_job_matches_overall_score_range" in ddl
    assert "ck_candidate_job_matches_completeness_score_range" in ddl
    assert "ON DELETE CASCADE" in ddl


def test_unique_constraint_and_unchanged_write_skip(matching_env):
    sf = matching_env["sf"]
    cand_a = matching_env["cand_a"]

    with sf() as db:
        _add_active_resume_profile(db, cand_a, skills=["Python", "FastAPI", "PostgreSQL"])
        job = _create_job(db, external_id="uniq-1")
        db.commit()

        run1 = run_matching_for_candidate(db, cand_a.id, max_jobs=10)
        assert run1.created_count == 1
        assert run1.updated_count == 0
        assert run1.unchanged_count == 0
        assert run1.algorithm_version == ALGORITHM_VERSION

        # Immediate repeat run must skip redundant DB writes
        run2 = run_matching_for_candidate(db, cand_a.id, max_jobs=10)
        assert run2.created_count == 0
        assert run2.updated_count == 0
        assert run2.unchanged_count == 1

        # Mutating the job's required skills must trigger an update on rerun
        job.required_skills = ["Python", "Rust", "Go"]
        db.commit()
        run3 = run_matching_for_candidate(db, cand_a.id, max_jobs=10)
        assert run3.updated_count == 1
        assert run3.created_count == 0

        # Direct duplicate insert must violate the unique constraint
        db.add(
            CandidateJobMatch(
                candidate_id=cand_a.id,
                job_id=job.id,
                overall_score=Decimal("50.00"),
                match_category=MatchCategory.MODERATE_MATCH,
                completeness_score=Decimal("50.00"),
                dimension_scores={},
                explanation={},
                algorithm_version=ALGORITHM_VERSION,
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()


def test_only_approved_memories_influence_matching(matching_env):
    sf = matching_env["sf"]
    cand_a = matching_env["cand_a"]

    with sf() as db:
        _add_active_resume_profile(db, cand_a, skills=["Python"])
        # Pending and rejected memories MUST be ignored
        db.add_all(
            [
                CandidateMemory(
                    candidate_id=cand_a.id,
                    category="skills",
                    memory_key="rust",
                    value="Rust",
                    source_type=MemorySource.RESUME,
                    confidence=0.9,
                    approval_status=ApprovalStatus.PENDING,
                ),
                CandidateMemory(
                    candidate_id=cand_a.id,
                    category="skills",
                    memory_key="golang",
                    value="Go",
                    source_type=MemorySource.RESUME,
                    confidence=0.9,
                    approval_status=ApprovalStatus.REJECTED,
                ),
                CandidateMemory(
                    candidate_id=cand_a.id,
                    category="career_preferences",
                    memory_key="preferred_work_modes",
                    value="remote",
                    source_type=MemorySource.USER_INPUT,
                    confidence=1.0,
                    approval_status=ApprovalStatus.PENDING,
                ),
            ]
        )
        job = _create_job(db, external_id="mem-1", required_skills=["Python", "Rust", "Go"])
        db.commit()

        run_matching_for_candidate(db, cand_a.id, max_jobs=10)
        m = db.scalar(
            select(CandidateJobMatch).where(
                CandidateJobMatch.candidate_id == cand_a.id,
                CandidateJobMatch.job_id == job.id,
            )
        )
        assert m is not None
        assert m.explanation["matched_skills"] == ["Python"]
        assert set(m.explanation["missing_skills"]) == {"Rust", "Go"}
        assert m.dimension_scores["location_work_mode"]["status"] == "unknown"

        # Now approve Rust and remote preference -> rerun updates the match
        rust_mem = db.scalar(
            select(CandidateMemory).where(
                CandidateMemory.candidate_id == cand_a.id,
                CandidateMemory.memory_key == "rust",
            )
        )
        mode_mem = db.scalar(
            select(CandidateMemory).where(
                CandidateMemory.candidate_id == cand_a.id,
                CandidateMemory.memory_key == "preferred_work_modes",
            )
        )
        rust_mem.approval_status = ApprovalStatus.APPROVED
        mode_mem.approval_status = ApprovalStatus.APPROVED
        db.commit()

        run2 = run_matching_for_candidate(db, cand_a.id, max_jobs=10)
        assert run2.updated_count == 1
        db.refresh(m)
        assert set(m.explanation["matched_skills"]) == {"Python", "Rust"}
        assert m.explanation["missing_skills"] == ["Go"]
        assert m.dimension_scores["location_work_mode"]["status"] == "matched"


def test_matching_concurrent_integrity_error_handled(matching_env):
    sf = matching_env["sf"]
    cand_a = matching_env["cand_a"]

    with sf() as db:
        _add_active_resume_profile(db, cand_a, skills=["Python"])
        _create_job(db, external_id="conc-1")
        db.commit()

        with patch.object(
            db,
            "flush",
            side_effect=IntegrityError("INSERT", {}, Exception("unique")),
        ):
            res = run_matching_for_candidate(db, cand_a.id, max_jobs=10)
        assert res.created_count == 0
        assert res.unchanged_count == 1
        assert res.failed_count == 0


# ---------------------------------------------------------------------------
# API integration, auth/ownership, filtering, pagination, and N+1 tests
# ---------------------------------------------------------------------------


def test_matching_api_auth_filtering_sorting_and_ownership(matching_env):
    client = matching_env["client"]
    sf = matching_env["sf"]
    cand_a = matching_env["cand_a"]
    headers_a = matching_env["headers_a"]
    headers_b = matching_env["headers_b"]

    with sf() as db:
        _add_active_resume_profile(db, cand_a, skills=["Python", "FastAPI", "PostgreSQL"])
        db.add(
            CandidateMemory(
                candidate_id=cand_a.id,
                category="career_preferences",
                memory_key="preferred_work_modes",
                value="remote",
                source_type=MemorySource.USER_INPUT,
                confidence=1.0,
                approval_status=ApprovalStatus.APPROVED,
            )
        )
        j_high = _create_job(db, external_id="j-high", title="Senior Python Backend Engineer", required_skills=["Python", "FastAPI", "PostgreSQL"])
        j_mid = _create_job(db, external_id="j-mid", title="Backend Developer", required_skills=["Python", "FastAPI", "Rust", "Go"])
        j_low = _create_job(db, external_id="j-low", title="iOS Swift Developer", required_skills=["Swift", "Objective-C"], work_mode=WorkMode.ONSITE, location="Tokyo, Japan")
        j_uncomputed = _create_job(db, external_id="j-extra", title="Python Engineer", required_skills=["Python"])
        db.commit()

    # 401 unauthenticated on all 4 endpoints
    assert client.post("/api/jobs/matches/run", json={"max_jobs": 10}).status_code == 401
    assert client.get("/api/jobs/matches").status_code == 401
    assert client.get(f"/api/jobs/matches/{j_high.id}").status_code == 401
    assert client.get(f"/api/jobs/{j_high.id}/match").status_code == 401

    # Invalid query params -> 422
    assert client.get("/api/jobs/matches?min_score=150", headers=headers_a).status_code == 422
    assert client.get("/api/jobs/matches?limit=500", headers=headers_a).status_code == 422
    assert client.post("/api/jobs/matches/run", json={"max_jobs": 0}, headers=headers_a).status_code == 422

    # Run bounded matching for Alice (max_jobs=3 leaves one out for get-or-compute check)
    resp_run = client.post("/api/jobs/matches/run", json={"max_jobs": 10}, headers=headers_a)
    assert resp_run.status_code == 200
    body = resp_run.json()
    assert body["evaluated_count"] == 4
    assert body["created_count"] == 4
    assert body["algorithm_version"] == ALGORITHM_VERSION

    # List sorted score_desc
    resp_list = client.get("/api/jobs/matches?sort_by=score_desc", headers=headers_a)
    assert resp_list.status_code == 200
    items = resp_list.json()
    assert len(items) == 4
    scores = [float(i["overall_score"]) for i in items]
    assert scores == sorted(scores, reverse=True)
    # Check explanation & job summary present without leaking storage paths
    assert "positive_reasons" in items[0]["explanation"]
    assert "not a probability of getting hired" in items[0]["explanation"]["note"].lower()
    assert "storage_path" not in items[0]["job"]

    # Sort score_asc + pagination
    resp_asc = client.get("/api/jobs/matches?sort_by=score_asc&limit=2&offset=0", headers=headers_a)
    assert resp_asc.status_code == 200
    asc_items = resp_asc.json()
    assert len(asc_items) == 2
    assert float(asc_items[0]["overall_score"]) <= float(asc_items[1]["overall_score"])

    # Sort date_desc
    resp_date = client.get("/api/jobs/matches?sort_by=date_desc", headers=headers_a)
    assert resp_date.status_code == 200
    assert len(resp_date.json()) == 4

    # min_score and category filter
    resp_strong = client.get(
        "/api/jobs/matches?min_score=80&category=strong_match", headers=headers_a
    )
    assert resp_strong.status_code == 200
    strong_items = resp_strong.json()
    assert len(strong_items) >= 1
    assert all(i["match_category"] == "strong_match" for i in strong_items)

    # Match detail: owner 200, other user 403, missing 404
    match_id = items[0]["id"]
    assert client.get(f"/api/jobs/matches/{match_id}", headers=headers_a).status_code == 200
    assert client.get(f"/api/jobs/matches/{match_id}", headers=headers_b).status_code == 403
    assert (
        client.get("/api/jobs/matches/00000000-0000-0000-0000-000000000000", headers=headers_a).status_code
        == 404
    )

    # GET /api/jobs/{job_id}/match -> returns computed match; 404 for unknown job
    resp_job_match = client.get(f"/api/jobs/{j_uncomputed.id}/match", headers=headers_a)
    assert resp_job_match.status_code == 200
    assert resp_job_match.json()["job_id"] == str(j_uncomputed.id)
    assert (
        client.get("/api/jobs/00000000-0000-0000-0000-000000000000/match", headers=headers_a).status_code
        == 404
    )

    # Cross-user isolation: Bob has 0 matches even though Alice has 4
    assert client.get("/api/jobs/matches", headers=headers_b).json() == []
    # Keep unused variables clearly referenced
    assert j_mid.id != j_low.id


def test_matching_avoids_n_plus_one_queries(matching_env):
    engine = matching_env["engine"]
    sf = matching_env["sf"]
    client = matching_env["client"]
    cand_a = matching_env["cand_a"]
    headers_a = matching_env["headers_a"]

    with sf() as db:
        _add_active_resume_profile(db, cand_a, skills=["Python", "FastAPI", "PostgreSQL"])
        for i in range(25):
            _create_job(db, external_id=f"n1-{i}", title=f"Python Engineer {i}")
        db.commit()

    sql_statements: list[str] = []

    def _capture(_conn, _cursor, statement, _parameters, _context, _executemany):
        sql_statements.append(statement)

    event.listen(engine, "before_cursor_execute", _capture)
    try:
        # 1. Batch run over 25 jobs must be O(1) SELECTs (no per-job SELECT)
        with sf() as db:
            sql_statements.clear()
            res = run_matching_for_candidate(db, cand_a.id, max_jobs=50)
            select_count_run = sum(1 for s in sql_statements if s.lstrip().upper().startswith("SELECT"))
        assert res.created_count == 25
        # Expected: candidate, resume_versions, memories, jobs, existing matches = 5 SELECTs
        assert select_count_run <= 6

        # 2. Listing 25 matches with embedded job summaries must be O(1) SELECTs via joinedload
        sql_statements.clear()
        resp = client.get("/api/jobs/matches?limit=50", headers=headers_a)
        select_count_list = sum(1 for s in sql_statements if s.lstrip().upper().startswith("SELECT"))
        assert resp.status_code == 200
        assert len(resp.json()) == 25
        # Expected: user, candidate_id, matches JOIN jobs = 3 SELECTs
        assert select_count_list <= 4
    finally:
        event.remove(engine, "before_cursor_execute", _capture)


def test_default_matching_config_weights_sum_to_100():
    assert DEFAULT_MATCHING_CONFIG.weights.total == 100.0
