import uuid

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
    ApprovalStatus,
    Candidate,
    CandidateMemory,
    MemorySource,
    ResumeVersion,
)
from app.services.profile_extraction import extract_candidate_profile
from app.services.resume_extraction import DocumentEmptyError
from tests.auth_helpers import make_test_settings, seed_owned_candidate

SAMPLE_FULL_RESUME = """Ada Lovelace
Senior Backend Engineer
Austin, TX | ada.lovelace@example.com | +1 (512) 555-0199

PROFESSIONAL SUMMARY
Backend engineer specializing in Python APIs, relational data modeling, and reliable pipelines.

TECHNICAL SKILLS
Languages: Python, SQL, Go
Frameworks & Tools: FastAPI, SQLAlchemy, PostgreSQL, Docker, python

WORK EXPERIENCE
Senior Backend Engineer | Analytical Engines Inc | Austin, TX | Jan 2022 - Present
- Designed FastAPI services backed by PostgreSQL
- Reduced API p95 latency by 35%

Software Engineer at Babbage Labs | 2019 - 2021
- Built automated document ingestion workflows

EDUCATION
B.S. Computer Science | University of Texas | 2015 - 2019
- Graduated with honors

PROJECTS
Autonomous Job Hunter | Python, FastAPI, PostgreSQL | 2025 - Present
- Implemented deterministic resume parsing and version tracking

CERTIFICATIONS
AWS Certified Solutions Architect | Amazon Web Services | 2024
PostgreSQL Associate Certificate - 2023

PUBLICATIONS
On Computing Engines, 1843
"""


@pytest.fixture()
def profile_env():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    session_factory = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )

    test_settings = make_test_settings(upload_dir="uploads")

    def _override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings

    with session_factory() as db:
        _, candidate, headers = seed_owned_candidate(
            db,
            test_settings,
            full_name="Original Candidate Name",
            email="original@example.com",
            location="Original City",
        )

        memory = CandidateMemory(
            candidate_id=candidate.id,
            category="skill",
            memory_key="core_language",
            value="Python",
            source_type=MemorySource.USER_INPUT,
            confidence=1.0,
            approval_status=ApprovalStatus.APPROVED,
        )
        db.add(memory)

        rv = ResumeVersion(
            candidate_id=candidate.id,
            version_number=1,
            original_filename="ada.pdf",
            mime_type="application/pdf",
            storage_path=f"{candidate.id}/server_file.pdf",
            file_hash="a" * 64,
            raw_text=SAMPLE_FULL_RESUME,
            structured_data=None,
            is_active=True,
        )
        db.add(rv)
        db.commit()
        ids = (candidate.id, rv.id, memory.id)

    with TestClient(app, headers=headers) as client:
        yield {
            "client": client,
            "session_factory": session_factory,
            "candidate_id": ids[0],
            "resume_version_id": ids[1],
            "memory_id": ids[2],
        }

    app.dependency_overrides.clear()
    engine.dispose()


def test_contact_details_and_summary_extracted():
    profile = extract_candidate_profile(SAMPLE_FULL_RESUME)

    assert profile.full_name is not None
    assert profile.full_name.value == "Ada Lovelace"
    assert profile.full_name.certainty == "high"
    assert profile.full_name.source_section == "header"

    assert profile.headline is not None
    assert profile.headline.value == "Senior Backend Engineer"

    assert profile.email is not None
    assert profile.email.value == "ada.lovelace@example.com"
    assert profile.email.certainty == "high"

    assert profile.phone is not None
    assert "555-0199" in profile.phone.value
    assert profile.phone.certainty == "high"

    assert profile.location is not None
    assert profile.location.value == "Austin, TX"

    assert profile.summary is not None
    assert "Python APIs" in profile.summary.value
    assert profile.summary.source_section == "summary"


def test_skills_extracted_and_deduplicated():
    profile = extract_candidate_profile(SAMPLE_FULL_RESUME)

    assert profile.skills == [
        "Python",
        "SQL",
        "Go",
        "FastAPI",
        "SQLAlchemy",
        "PostgreSQL",
        "Docker",
    ]
    assert profile.skills_source_text is not None
    assert "Languages:" in profile.skills_source_text


def test_education_and_experience_extracted_with_source_text():
    profile = extract_candidate_profile(SAMPLE_FULL_RESUME)

    assert len(profile.experience) == 2
    exp1, exp2 = profile.experience
    assert exp1.title == "Senior Backend Engineer"
    assert exp1.company == "Analytical Engines Inc"
    assert exp1.location == "Austin, TX"
    assert exp1.date_range == "Jan 2022 - Present"
    assert "Designed FastAPI services backed by PostgreSQL" in exp1.highlights
    assert "Senior Backend Engineer" in exp1.source_text

    assert exp2.title == "Software Engineer"
    assert exp2.company == "Babbage Labs"
    assert exp2.date_range == "2019 - 2021"
    assert exp2.highlights == ["Built automated document ingestion workflows"]

    assert len(profile.education) == 1
    edu = profile.education[0]
    assert edu.degree == "B.S. Computer Science"
    assert edu.institution == "University of Texas"
    assert edu.date_range == "2015 - 2019"
    assert edu.details == ["Graduated with honors"]
    assert "University of Texas" in edu.source_text


def test_projects_and_certifications_extracted_without_unmapped_bleed():
    profile = extract_candidate_profile(SAMPLE_FULL_RESUME)

    assert len(profile.projects) == 1
    proj = profile.projects[0]
    assert proj.name == "Autonomous Job Hunter"
    assert proj.date_range == "2025 - Present"
    assert proj.technologies == ["Python", "FastAPI", "PostgreSQL"]
    assert proj.highlights == ["Implemented deterministic resume parsing and version tracking"]

    assert len(profile.certifications) == 2
    assert profile.certifications[0].name == "AWS Certified Solutions Architect"
    assert profile.certifications[0].issuer == "Amazon Web Services"
    assert profile.certifications[0].date == "2024"
    assert profile.certifications[1].name == "PostgreSQL Associate Certificate"
    assert profile.certifications[1].date == "2023"

    # Unknown ALL-CAPS heading should be isolated rather than merged into certifications.
    assert "publications" in profile.unmapped_sections
    assert all("On Computing Engines" not in c.name for c in profile.certifications)


def test_unusual_section_order_and_heading_aliases():
    text = """=== CERTIFICATIONS: ===
Linux Foundation Certified SysAdmin - 2023

TECHNICAL PROJECTS
Parser Engine
Stack: Python, PyMuPDF
- Extracted PDF text cleanly

ACADEMIC BACKGROUND
M.Sc. Data Science | Imperial College | 2018 - 2020

EMPLOYMENT HISTORY
Data Engineer | DataCorp | 2020 - 2024
- Maintained ETL pipelines

TECH STACK
- Python
- Airflow
"""
    profile = extract_candidate_profile(text)

    assert profile.detected_sections == [
        "certifications",
        "projects",
        "education",
        "experience",
        "skills",
    ]
    assert len(profile.certifications) == 1
    assert len(profile.projects) == 1
    assert profile.projects[0].technologies == ["Python", "PyMuPDF"]
    assert len(profile.education) == 1
    assert len(profile.experience) == 1
    assert profile.skills == ["Python", "Airflow"]


def test_missing_sections_and_no_hallucinated_fields():
    profile = extract_candidate_profile(
        "EXPERIENCE\n- Worked on internal APIs\n"
    )

    assert profile.full_name is None
    assert profile.email is None
    assert profile.phone is None
    assert profile.location is None
    assert profile.headline is None
    assert profile.summary is None
    assert profile.skills == []
    assert profile.education == []
    assert profile.projects == []
    assert profile.certifications == []
    assert len(profile.experience) == 1
    assert profile.experience[0].company is None
    assert profile.experience[0].date_range is None


def test_ambiguous_fields_marked_uncertain_with_warnings():
    text = """Ada Lovelace
Mary Somerville
ada@example.com | backup@example.com
+1 (512) 555-0100 | +1 (512) 555-0200
"""
    profile = extract_candidate_profile(text)

    assert profile.full_name is None
    assert profile.email is not None
    assert profile.email.certainty == "low"
    assert profile.phone is not None
    assert profile.phone.certainty == "low"
    assert len(profile.warnings) == 3


def test_empty_or_unextracted_resume_rejected(profile_env):
    with pytest.raises(DocumentEmptyError):
        extract_candidate_profile("   \n\t ")

    with profile_env["session_factory"]() as db:
        empty_rv = ResumeVersion(
            candidate_id=profile_env["candidate_id"],
            version_number=2,
            original_filename="empty.pdf",
            mime_type="application/pdf",
            storage_path=f"{profile_env['candidate_id']}/empty.pdf",
            file_hash="b" * 64,
            raw_text="",
            structured_data=None,
            is_active=False,
        )
        db.add(empty_rv)
        db.commit()
        empty_rv_id = empty_rv.id

    r_empty = profile_env["client"].post(f"/api/resumes/{empty_rv_id}/extract-profile")
    assert r_empty.status_code == 422

    r_missing = profile_env["client"].post(f"/api/resumes/{uuid.uuid4()}/extract-profile")
    assert r_missing.status_code == 404


def test_api_endpoint_preserves_candidate_memories_and_history(profile_env):
    rv_id = profile_env["resume_version_id"]
    candidate_id = profile_env["candidate_id"]
    memory_id = profile_env["memory_id"]

    response = profile_env["client"].post(f"/api/resumes/{rv_id}/extract-profile")
    assert response.status_code == 200
    payload = response.json()

    assert payload["resume_version_id"] == str(rv_id)
    assert payload["candidate_id"] == str(candidate_id)
    assert payload["version_number"] == 1
    assert payload["extraction_method"] == "deterministic_v1"
    assert payload["profile"]["full_name"]["value"] == "Ada Lovelace"
    assert "storage_path" not in response.text
    assert "server_file.pdf" not in response.text

    # Existing Candidate, approved CandidateMemory, and ResumeVersion must be untouched.
    with profile_env["session_factory"]() as db:
        candidate = db.get(Candidate, candidate_id)
        memory = db.get(CandidateMemory, memory_id)
        rv = db.get(ResumeVersion, rv_id)

        assert candidate is not None
        assert candidate.full_name == "Original Candidate Name"
        assert candidate.email == "original@example.com"
        assert candidate.location == "Original City"

        assert memory is not None
        assert memory.approval_status is ApprovalStatus.APPROVED
        assert memory.value == "Python"

        assert rv is not None
        assert rv.raw_text == SAMPLE_FULL_RESUME
        assert rv.structured_data is None
