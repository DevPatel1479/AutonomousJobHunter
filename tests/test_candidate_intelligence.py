import io
import uuid
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.models import (
    Candidate,
    CandidateMemory,
    ResumeVersion,
)
from tests.auth_helpers import make_test_settings, seed_owned_candidate

PDF_MIME = "application/pdf"
DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


def _make_pdf(lines: list[str]) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line)
        y += 18
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx(lines: list[str]) -> bytes:
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _stored_files(upload_dir: Path) -> list[Path]:
    if not upload_dir.exists():
        return []
    return [p for p in upload_dir.rglob("*") if p.is_file()]


@pytest.fixture()
def ci_env(tmp_path: Path):
    upload_dir = tmp_path / "uploads"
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

    test_settings = make_test_settings(
        upload_dir=str(upload_dir),
        max_upload_size_bytes=5 * 1024 * 1024,
    )

    def _override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings

    with session_factory() as db:
        _, c1, headers = seed_owned_candidate(
            db,
            test_settings,
            full_name="Original DB Name",
            email="original@example.com",
            location="Original DB City",
        )
        _, c2, _ = seed_owned_candidate(
            db,
            test_settings,
            full_name="Second Candidate",
            email="second@example.com",
        )
        db.commit()
        ids = (c1.id, c2.id)

    with TestClient(app, headers=headers) as client:
        yield {
            "client": client,
            "engine": engine,
            "session_factory": session_factory,
            "upload_dir": upload_dir,
            "c1_id": ids[0],
            "c2_id": ids[1],
        }

    app.dependency_overrides.clear()
    engine.dispose()


def test_profile_for_candidate_with_no_resume_and_missing_candidate(ci_env):
    client = ci_env["client"]
    c1_id = str(ci_env["c1_id"])

    assert client.get(f"/api/candidates/{uuid.uuid4()}/profile").status_code == 404
    assert (
        client.post(
            f"/api/candidates/{uuid.uuid4()}/resumes/process",
            files={"file": ("cv.pdf", _make_pdf(["Hi"]), PDF_MIME)},
        ).status_code
        == 404
    )

    response = client.get(f"/api/candidates/{c1_id}/profile")
    assert response.status_code == 200
    payload = response.json()
    assert payload["candidate"]["full_name"] == "Original DB Name"
    assert payload["resume_version_count"] == 0
    assert payload["latest_active_resume"] is None
    assert payload["extracted_profile_source"] == "unavailable"
    assert payload["extracted_profile"] is None
    assert payload["approved_memories"] == []
    assert payload["pending_memories"] == []
    assert payload["rejected_memories"] == []
    assert payload["reusable_approved_answers"] == []
    assert "upload_active_resume" in payload["processing_status"]["incomplete_steps"]


def test_complete_pipeline_review_answer_filtering_and_no_n_plus_one(ci_env):
    client = ci_env["client"]
    c1_id = str(ci_env["c1_id"])
    c2_id = str(ci_env["c2_id"])

    v1_pdf = _make_pdf(
        [
            "Ada Lovelace",
            "Backend Engineer",
            "Austin, TX | ada@example.com",
            "TECHNICAL SKILLS",
            "Python, FastAPI, PostgreSQL",
            "WORK EXPERIENCE",
            "Backend Engineer | Analytical Engines | 2021 - 2024",
            "• Built FastAPI APIs",
        ]
    )

    # 1. Upload + extract text + extract profile + propose pending memories in one call.
    proc = client.post(
        f"/api/candidates/{c1_id}/resumes/process",
        files={"file": ("ada_v1.pdf", v1_pdf, PDF_MIME)},
    )
    assert proc.status_code == 201
    p_data = proc.json()
    assert p_data["change_classification"] == "initial_upload"
    assert p_data["text_extraction_status"] == "completed"
    assert p_data["profile_extraction_status"] == "completed"
    assert p_data["memory_proposal_status"] == "completed"
    assert p_data["created_memory_count"] > 0
    assert all(m["approval_status"] == "pending" for m in p_data["created_memories"])
    assert "raw_text" not in p_data
    assert "storage_path" not in p_data
    assert str(ci_env["upload_dir"]) not in proc.text

    # Candidate DB row must NEVER be overwritten by resume extraction.
    with ci_env["session_factory"]() as db:
        cand = db.get(Candidate, ci_env["c1_id"])
        assert cand.full_name == "Original DB Name"
        assert cand.email == "original@example.com"

    # 2. Approve one memory, reject one memory, verify cross-candidate ownership check.
    memories = p_data["created_memories"]
    to_approve = next(m for m in memories if m["memory_key"] == "headline")
    to_reject = next(m for m in memories if m["memory_key"] == "python")

    assert (
        client.post(
            f"/api/candidates/{c2_id}/memories/{to_approve['id']}/approve"
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/memories/{to_approve['id']}/approve",
            params={"candidate_id": c2_id},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/candidates/{c1_id}/memories/{to_approve['id']}/approve"
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/candidates/{c1_id}/memories/{to_reject['id']}/reject"
        ).status_code
        == 200
    )

    # 3. Seed answers: 1 approved general, 1 pending general, 1 approved job-specific.
    gen_approved = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "What is your notice period?",
            "answer": "30 days",
            "category": "notice_period",
        },
    ).json()
    client.post(
        f"/api/answers/{gen_approved['id']}/approve",
        json={"candidate_id": c1_id},
    )
    client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "Earliest start date?",
            "answer": "Next month",
            "category": "availability",
        },
    )
    job_specific = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "Why Acme?",
            "answer": "Love Acme's mission.",
            "category": "job_specific_motivation",
            "job_context": "acme-2026",
        },
    ).json()
    client.post(
        f"/api/answers/{job_specific['id']}/approve",
        json={"candidate_id": c1_id},
    )

    # 4. Retrieve consolidated profile & count SQL queries to ensure no N+1.
    executed_sql: list[str] = []

    def _count_sql(_conn, _cursor, statement, _params, _context, _many):
        executed_sql.append(statement)

    event.listen(ci_env["engine"], "before_cursor_execute", _count_sql)
    try:
        profile_resp = client.get(f"/api/candidates/{c1_id}/profile")
    finally:
        event.remove(ci_env["engine"], "before_cursor_execute", _count_sql)

    assert profile_resp.status_code == 200
    assert len(executed_sql) <= 6  # 1 user + 1 authz + 1 candidate + 3 selectinload (no N+1)

    prof = profile_resp.json()
    assert prof["resume_version_count"] == 1
    assert prof["latest_active_resume"]["version_number"] == 1
    assert prof["extracted_profile_source"] == "stored_snapshot"
    assert prof["extracted_from_resume_version_id"] == p_data["resume"]["id"]
    assert "raw_text" not in profile_resp.text
    assert "storage_path" not in profile_resp.text
    assert str(ci_env["upload_dir"]) not in profile_resp.text

    assert [m["id"] for m in prof["approved_memories"]] == [to_approve["id"]]
    assert [m["id"] for m in prof["rejected_memories"]] == [to_reject["id"]]
    assert len(prof["pending_memories"]) == len(memories) - 2
    assert [a["id"] for a in prof["reusable_approved_answers"]] == [gen_approved["id"]]


def test_formatting_only_reprocessing_and_content_change_versions(ci_env):
    client = ci_env["client"]
    c1_id = str(ci_env["c1_id"])

    v1_pdf = _make_pdf(
        [
            "Ada Lovelace",
            "Backend Engineer",
            "Austin, TX | ada@example.com",
            "TECHNICAL SKILLS",
            "Python, FastAPI",
        ]
    )
    # Same normalized content, different file format (DOCX) and extra spacing.
    v2_docx = _make_docx(
        [
            "Ada   Lovelace",
            "Backend Engineer",
            "",
            "Austin, TX | ada@example.com",
            "",
            "TECHNICAL SKILLS",
            "Python,   FastAPI",
        ]
    )
    # Meaningful content change (Senior Backend Engineer + PostgreSQL).
    v3_pdf = _make_pdf(
        [
            "Ada Lovelace",
            "Senior Backend Engineer",
            "Austin, TX | ada@example.com",
            "TECHNICAL SKILLS",
            "Python, FastAPI, PostgreSQL",
        ]
    )

    r1 = client.post(
        f"/api/candidates/{c1_id}/resumes/process",
        files={"file": ("v1.pdf", v1_pdf, PDF_MIME)},
    )
    assert r1.status_code == 201
    v1_id = r1.json()["resume"]["id"]
    v1_headline = next(
        m for m in r1.json()["created_memories"] if m["memory_key"] == "headline"
    )
    client.post(f"/api/candidates/{c1_id}/memories/{v1_headline['id']}/approve")

    # Formatting-only DOCX -> skips creating new memory proposals!
    r2 = client.post(
        f"/api/candidates/{c1_id}/resumes/process",
        files={"file": ("v2.docx", v2_docx, DOCX_MIME)},
    )
    assert r2.status_code == 201
    assert r2.json()["change_classification"] == "formatting_only"
    assert r2.json()["memory_proposal_status"] == "skipped_no_content_change"
    assert r2.json()["created_memory_count"] == 0
    assert r2.json()["previous_active_resume_id"] == v1_id

    # Content changed -> creates new pending proposals & surfaces conflict against approved v1 headline.
    r3 = client.post(
        f"/api/candidates/{c1_id}/resumes/process",
        files={"file": ("v3.pdf", v3_pdf, PDF_MIME)},
    )
    assert r3.status_code == 201
    assert r3.json()["change_classification"] == "content_changed"
    assert r3.json()["memory_proposal_status"] == "completed"
    assert r3.json()["created_memory_count"] >= 2  # Senior headline + PostgreSQL
    assert r3.json()["conflict_count"] >= 1

    profile = client.get(f"/api/candidates/{c1_id}/profile").json()
    assert profile["resume_version_count"] == 3
    assert profile["latest_active_resume"]["version_number"] == 3
    assert profile["processing_status"]["has_unresolved_conflicts"] is True


def test_incomplete_extraction_reported_accurately(ci_env):
    client = ci_env["client"]
    c1_id = str(ci_env["c1_id"])

    # Valid PDF structure with no extractable text layer (simulates scanned resume).
    doc = pymupdf.open()
    doc.new_page()
    blank_pdf = doc.tobytes()
    doc.close()

    resp = client.post(
        f"/api/candidates/{c1_id}/resumes/process",
        files={"file": ("scanned.pdf", blank_pdf, PDF_MIME)},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["text_extraction_status"] == "empty"
    assert data["profile_extraction_status"] == "skipped_no_text"
    assert data["memory_proposal_status"] == "skipped_no_text"
    assert data["created_memory_count"] == 0
    assert data["warnings"]

    profile = client.get(f"/api/candidates/{c1_id}/profile").json()
    assert profile["extracted_profile"] is None
    assert profile["extracted_profile_source"] == "unavailable"
    assert "extract_resume_text" in profile["processing_status"]["incomplete_steps"]
    assert "extract_structured_profile" in profile["processing_status"]["incomplete_steps"]


def test_pipeline_rolls_back_transaction_and_cleans_file_on_db_failure(ci_env):
    client = ci_env["client"]
    c1_id = str(ci_env["c1_id"])
    upload_dir = ci_env["upload_dir"]

    v1_pdf = _make_pdf(["Ada Lovelace", "Backend Engineer", "ada@example.com"])
    v2_pdf = _make_pdf(["Ada Lovelace", "Staff Engineer", "ada@example.com"])

    r1 = client.post(
        f"/api/candidates/{c1_id}/resumes/process",
        files={"file": ("v1.pdf", v1_pdf, PDF_MIME)},
    )
    assert r1.status_code == 201
    files_after_v1 = _stored_files(upload_dir)
    assert len(files_after_v1) == 1

    with ci_env["session_factory"]() as db:
        memory_count_before = len(db.scalars(select(CandidateMemory)).all())

    with patch.object(
        Session,
        "commit",
        side_effect=OperationalError("INSERT", {}, Exception("simulated tx failure")),
    ):
        r2 = client.post(
            f"/api/candidates/{c1_id}/resumes/process",
            files={"file": ("v2.pdf", v2_pdf, PDF_MIME)},
        )

    assert r2.status_code == 500
    assert "simulated tx failure" not in r2.text

    # File written for v2 must be deleted; v1 file must remain untouched.
    assert _stored_files(upload_dir) == files_after_v1

    with ci_env["session_factory"]() as db:
        versions = db.scalars(select(ResumeVersion)).all()
        assert len(versions) == 1
        assert versions[0].version_number == 1
        assert versions[0].is_active is True
        assert len(db.scalars(select(CandidateMemory)).all()) == memory_count_before
