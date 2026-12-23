import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.models import (
    ApprovalStatus,
    CandidateMemory,
    MemorySource,
    ResumeVersion,
)
from tests.auth_helpers import make_test_settings, seed_owned_candidate

RESUME_V1 = """Ada Lovelace
Backend Engineer
Austin, TX | ada@example.com

TECHNICAL SKILLS
Python, FastAPI, PostgreSQL

WORK EXPERIENCE
Backend Engineer | Analytical Engines | Austin, TX | 2021 - 2024
- Built REST APIs

EDUCATION
B.S. Computer Science | University of Texas | 2017 - 2021

PROJECTS
Job Hunter | Python, FastAPI | 2024 - Present
- Built resume ingestion pipeline

CERTIFICATIONS
AWS Cloud Practitioner | AWS | 2023
"""

RESUME_V2 = """Ada Lovelace
Senior Backend Engineer
Remote | ada@example.com

TECHNICAL SKILLS
Python, FastAPI, PostgreSQL, Docker

WORK EXPERIENCE
Backend Engineer | Analytical Engines | Austin, TX | 2021 - 2025
- Built scalable REST APIs

EDUCATION
B.S. Computer Science | University of Texas | 2017 - 2021
"""


@pytest.fixture()
def memory_env():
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
            full_name="Ada Lovelace",
            email="ada@example.com",
        )

        v1 = ResumeVersion(
            candidate_id=candidate.id,
            version_number=1,
            original_filename="ada_v1.pdf",
            mime_type="application/pdf",
            storage_path=f"{candidate.id}/secret_v1.pdf",
            file_hash="1" * 64,
            raw_text=RESUME_V1,
            is_active=False,
        )
        v2 = ResumeVersion(
            candidate_id=candidate.id,
            version_number=2,
            original_filename="ada_v2.pdf",
            mime_type="application/pdf",
            storage_path=f"{candidate.id}/secret_v2.pdf",
            file_hash="2" * 64,
            raw_text=RESUME_V2,
            is_active=True,
        )
        db.add_all([v1, v2])
        db.commit()
        ids = (candidate.id, v1.id, v2.id)

    with TestClient(app, headers=headers) as client:
        yield {
            "client": client,
            "session_factory": session_factory,
            "candidate_id": ids[0],
            "v1_id": ids[1],
            "v2_id": ids[2],
        }

    app.dependency_overrides.clear()
    engine.dispose()


def test_propose_memories_sets_pending_status_and_provenance(memory_env):
    client = memory_env["client"]
    v1_id = memory_env["v1_id"]
    candidate_id = memory_env["candidate_id"]

    response = client.post(f"/api/memories/propose/{v1_id}")
    assert response.status_code == 200
    payload = response.json()

    assert payload["candidate_id"] == str(candidate_id)
    assert payload["resume_version_id"] == str(v1_id)
    assert payload["version_number"] == 1
    assert payload["created_count"] > 0
    assert payload["skipped_duplicate_count"] == 0
    assert payload["conflict_count"] == 0
    assert "storage_path" not in response.text
    assert "secret_v1.pdf" not in response.text

    categories = {m["category"] for m in payload["created_memories"]}
    assert {
        "professional_details",
        "location_preferences",
        "skills",
        "education",
        "experience",
        "projects",
        "certifications",
    }.issubset(categories)

    for mem in payload["created_memories"]:
        assert mem["approval_status"] == "pending"
        assert mem["source_type"] == "resume"
        assert mem["resume_version_id"] == str(v1_id)
        assert mem["source_reference"].startswith("resume:v1:")
        assert 0.0 < mem["confidence"] < 1.0


def test_reprocessing_same_resume_creates_no_duplicates(memory_env):
    client = memory_env["client"]
    v1_id = memory_env["v1_id"]

    first = client.post(f"/api/memories/propose/{v1_id}")
    assert first.status_code == 200
    initial_count = first.json()["created_count"]

    second = client.post(f"/api/memories/propose/{v1_id}")
    assert second.status_code == 200
    assert second.json()["created_count"] == 0
    assert second.json()["skipped_duplicate_count"] == initial_count

    with memory_env["session_factory"]() as db:
        rows = db.scalars(select(CandidateMemory)).all()
        assert len(rows) == initial_count


def test_approve_reject_workflow_and_history_preservation(memory_env):
    client = memory_env["client"]
    v1_id = memory_env["v1_id"]
    candidate_id = memory_env["candidate_id"]

    proposed = client.post(f"/api/memories/propose/{v1_id}").json()["created_memories"]
    first_id = proposed[0]["id"]
    second_id = proposed[1]["id"]

    approved = client.post(f"/api/memories/{first_id}/approve")
    assert approved.status_code == 200
    assert approved.json()["approval_status"] == "approved"

    # Re-approving or rejecting an already-approved memory is blocked.
    assert client.post(f"/api/memories/{first_id}/approve").status_code == 409
    assert client.post(f"/api/memories/{first_id}/reject").status_code == 409

    rejected = client.post(f"/api/memories/{second_id}/reject")
    assert rejected.status_code == 200
    assert rejected.json()["approval_status"] == "rejected"

    # Rejected row must remain preserved in DB and not be re-created on reprocess.
    with memory_env["session_factory"]() as db:
        persisted = db.get(CandidateMemory, uuid.UUID(second_id))
        assert persisted is not None
        assert persisted.approval_status is ApprovalStatus.REJECTED

    reprocess = client.post(f"/api/memories/propose/{v1_id}").json()
    assert reprocess["created_count"] == 0

    # List endpoint filtering
    approved_list = client.get(
        f"/api/memories/candidates/{candidate_id}",
        params={"approval_status": "approved"},
    ).json()
    assert [m["id"] for m in approved_list] == [first_id]


def test_conflicts_preserve_approved_and_user_confirmed_memories(memory_env):
    client = memory_env["client"]
    candidate_id = memory_env["candidate_id"]
    v1_id = memory_env["v1_id"]
    v2_id = memory_env["v2_id"]

    # Seed an approved user-confirmed location memory (strongest authority).
    with memory_env["session_factory"]() as db:
        user_location = CandidateMemory(
            candidate_id=candidate_id,
            resume_version_id=None,
            category="location_preferences",
            memory_key="current_location",
            value="Austin, TX",
            source_type=MemorySource.USER_INPUT,
            source_reference="user:profile_form",
            confidence=1.0,
            approval_status=ApprovalStatus.APPROVED,
        )
        db.add(user_location)
        db.commit()
        user_location_id = user_location.id

    # Process v1 and approve v1's headline memory.
    v1_res = client.post(f"/api/memories/propose/{v1_id}").json()
    v1_headline = next(
        m for m in v1_res["created_memories"] if m["memory_key"] == "headline"
    )
    assert client.post(f"/api/memories/{v1_headline['id']}/approve").status_code == 200

    # Process v2 containing changed headline, location, experience dates, and new skill.
    v2_res = client.post(f"/api/memories/propose/{v2_id}").json()
    assert v2_res["created_count"] >= 4  # headline, location, experience, Docker
    assert v2_res["conflict_count"] >= 3

    conflicts = client.get(f"/api/memories/candidates/{candidate_id}/conflicts").json()
    conflict_by_key = {(c["category"], c["memory_key"]): c for c in conflicts}

    # User-confirmed approved location must remain intact and hold highest authority.
    loc_conflict = conflict_by_key[("location_preferences", "current_location")]
    assert loc_conflict["highest_authority_memory_id"] == str(user_location_id)
    assert "user-confirmed" in loc_conflict["authority_note"]

    # Approved v1 headline must remain intact and hold highest authority over v2 proposal.
    headline_conflict = conflict_by_key[("professional_details", "headline")]
    assert headline_conflict["highest_authority_memory_id"] == v1_headline["id"]

    # Resolving the location conflict by rejecting v2's pending proposal removes the conflict
    # while keeping both rows in history.
    v2_loc = next(
        m for m in loc_conflict["memories"] if m["id"] != str(user_location_id)
    )
    assert v2_loc["approval_status"] == "pending"
    assert client.post(f"/api/memories/{v2_loc['id']}/reject").status_code == 200

    remaining_conflicts = client.get(
        f"/api/memories/candidates/{candidate_id}/conflicts"
    ).json()
    remaining_keys = {(c["category"], c["memory_key"]) for c in remaining_conflicts}
    assert ("location_preferences", "current_location") not in remaining_keys
    assert ("professional_details", "headline") in remaining_keys

    # Existing approved rows must be untouched.
    with memory_env["session_factory"]() as db:
        assert db.get(CandidateMemory, user_location_id).approval_status is ApprovalStatus.APPROVED
        assert db.get(CandidateMemory, uuid.UUID(v1_headline["id"])).approval_status is ApprovalStatus.APPROVED
        assert db.get(CandidateMemory, uuid.UUID(v2_loc["id"])).approval_status is ApprovalStatus.REJECTED


def test_error_handling_for_missing_or_unextracted_records(memory_env):
    client = memory_env["client"]
    candidate_id = memory_env["candidate_id"]

    assert client.post(f"/api/memories/propose/{uuid.uuid4()}").status_code == 404
    assert client.get(f"/api/memories/candidates/{uuid.uuid4()}").status_code == 404
    assert client.get(f"/api/memories/candidates/{uuid.uuid4()}/conflicts").status_code == 404
    assert client.post(f"/api/memories/{uuid.uuid4()}/approve").status_code == 404
    assert client.post(f"/api/memories/{uuid.uuid4()}/reject").status_code == 404

    with memory_env["session_factory"]() as db:
        unextracted = ResumeVersion(
            candidate_id=candidate_id,
            version_number=3,
            original_filename="blank.pdf",
            mime_type="application/pdf",
            storage_path=f"{candidate_id}/blank.pdf",
            file_hash="3" * 64,
            raw_text="",
            is_active=False,
        )
        db.add(unextracted)
        db.commit()
        unextracted_id = unextracted.id

    assert client.post(f"/api/memories/propose/{unextracted_id}").status_code == 422
