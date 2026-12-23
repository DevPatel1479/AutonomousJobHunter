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
    ApplicationAnswer,
    ApprovalStatus,
    CandidateMemory,
)
from tests.auth_helpers import make_test_settings, seed_owned_candidate


@pytest.fixture()
def answer_env():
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
        _, c1, headers = seed_owned_candidate(
            db,
            test_settings,
            full_name="Ada Lovelace",
            email="ada@example.com",
        )
        _, c2, _ = seed_owned_candidate(
            db,
            test_settings,
            full_name="Alan Turing",
            email="alan@example.com",
        )
        db.commit()
        ids = (c1.id, c2.id)

    with TestClient(app, headers=headers) as client:
        yield {
            "client": client,
            "session_factory": session_factory,
            "c1_id": ids[0],
            "c2_id": ids[1],
        }

    app.dependency_overrides.clear()
    engine.dispose()


def test_create_answer_starts_pending_with_normalized_key(answer_env):
    client = answer_env["client"]
    c1_id = str(answer_env["c1_id"])

    response = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "What is your notice period?",
            "answer": "30 days",
            "category": "notice_period",
        },
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["approval_status"] == "pending"
    assert payload["normalized_question_key"] == "what_is_your_notice_period"
    assert payload["category"] == "notice_period"
    assert payload["is_job_specific"] is False
    assert payload["job_context"] is None
    assert payload["is_sensitive"] is False
    assert payload["created_at"] is not None
    assert payload["updated_at"] is not None


def test_duplicate_equivalent_question_rejected(answer_env):
    client = answer_env["client"]
    c1_id = str(answer_env["c1_id"])

    r1 = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "What is your notice period?",
            "answer": "30 days",
            "category": "notice_period",
        },
    )
    assert r1.status_code == 201

    r2 = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "  what is your   notice period?? ",
            "answer": "2 weeks",
            "category": "notice_period",
        },
    )
    assert r2.status_code == 409


def test_sensitive_answer_requires_explicit_confirmation(answer_env):
    client = answer_env["client"]
    c1_id = str(answer_env["c1_id"])

    created = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "Are you legally authorized to work without sponsorship?",
            "answer": "Yes",
            "category": "eligibility_work_authorization",
        },
    )
    assert created.status_code == 201
    answer_id = created.json()["id"]
    assert created.json()["is_sensitive"] is True
    assert created.json()["requires_explicit_confirmation"] is True

    # Keyword-based detection even under custom_questions
    keyword_sensitive = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "Will you require visa sponsorship in the future?",
            "answer": "No",
            "category": "custom_questions",
        },
    )
    assert keyword_sensitive.status_code == 201
    assert keyword_sensitive.json()["is_sensitive"] is True

    # Approval without explicit confirmation must fail.
    unconfirmed = client.post(
        f"/api/answers/{answer_id}/approve",
        json={"candidate_id": c1_id, "explicit_confirmation": False},
    )
    assert unconfirmed.status_code == 422

    # Approval with explicit confirmation succeeds.
    confirmed = client.post(
        f"/api/answers/{answer_id}/approve",
        json={"candidate_id": c1_id, "explicit_confirmation": True},
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["approval_status"] == "approved"


def test_job_specific_isolation_and_no_memory_side_effects(answer_env):
    client = answer_env["client"]
    c1_id = str(answer_env["c1_id"])

    # job_specific_motivation without job_context must be rejected.
    missing_ctx = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "Why do you want to work here?",
            "answer": "I admire your engineering culture.",
            "category": "job_specific_motivation",
        },
    )
    assert missing_ctx.status_code == 422

    # Create two isolated job-specific answers for the exact same question.
    job_a = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "Why do you want to work here?",
            "answer": "Excited about Acme's distributed systems.",
            "category": "job_specific_motivation",
            "job_context": "acme-backend-2026",
        },
    ).json()
    job_b = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "Why do you want to work here?",
            "answer": "Passionate about Globex's developer tools.",
            "category": "job_specific_motivation",
            "job_context": "globex-platform-2026",
        },
    ).json()

    assert client.post(
        f"/api/answers/{job_a['id']}/approve",
        json={"candidate_id": c1_id},
    ).status_code == 200
    assert client.post(
        f"/api/answers/{job_b['id']}/approve",
        json={"candidate_id": c1_id},
    ).status_code == 200

    # General search (no job_context) must NOT return job-specific answers.
    general_hits = client.get(
        f"/api/answers/candidates/{c1_id}/search",
        params={"question": "Why do you want to work here?"},
    ).json()
    assert general_hits == []

    # Scoped search returns ONLY the matching job's answer.
    acme_hits = client.get(
        f"/api/answers/candidates/{c1_id}/search",
        params={
            "question": "Why do you want to work here?",
            "job_context": "acme-backend-2026",
        },
    ).json()
    assert len(acme_hits) == 1
    assert acme_hits[0]["answer"]["id"] == job_a["id"]
    assert acme_hits[0]["match_score"] == 1.0
    assert acme_hits[0]["is_reusable"] is True

    # One-time answers must NEVER automatically create CandidateMemory rows.
    with answer_env["session_factory"]() as db:
        assert db.scalars(select(CandidateMemory)).all() == []


def test_search_reusable_only_and_token_matching(answer_env):
    client = answer_env["client"]
    c1_id = str(answer_env["c1_id"])

    approved_ans = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "What is your current notice period?",
            "answer": "30 days",
            "category": "notice_period",
        },
    ).json()
    client.post(
        f"/api/answers/{approved_ans['id']}/approve",
        json={"candidate_id": c1_id},
    )

    pending_ans = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "When is your earliest start availability?",
            "answer": "Next month",
            "category": "availability",
        },
    ).json()

    # Default reusable_only=true returns only approved match.
    reusable_hits = client.get(
        f"/api/answers/candidates/{c1_id}/search",
        params={"question": "notice period duration"},
    ).json()
    assert len(reusable_hits) == 1
    assert reusable_hits[0]["answer"]["id"] == approved_ans["id"]
    assert reusable_hits[0]["is_reusable"] is True

    # Pending answer hidden when reusable_only=true, visible when false.
    assert (
        client.get(
            f"/api/answers/candidates/{c1_id}/search",
            params={"category": "availability"},
        ).json()
        == []
    )
    all_avail = client.get(
        f"/api/answers/candidates/{c1_id}/search",
        params={"category": "availability", "reusable_only": False},
    ).json()
    assert len(all_avail) == 1
    assert all_avail[0]["answer"]["id"] == pending_ans["id"]
    assert all_avail[0]["is_reusable"] is False

    # Missing both question and category -> 422.
    assert client.get(f"/api/answers/candidates/{c1_id}/search").status_code == 422


def test_update_preserves_approved_history_and_reject_is_immutable(answer_env):
    client = answer_env["client"]
    c1_id = str(answer_env["c1_id"])

    created = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "Preferred work mode?",
            "answer": "Hybrid",
            "category": "work_preferences",
        },
    ).json()

    # Pending answer updates in place.
    updated_pending = client.patch(
        f"/api/answers/{created['id']}",
        json={"candidate_id": c1_id, "answer": "Remote preferred"},
    )
    assert updated_pending.status_code == 200
    assert updated_pending.json()["id"] == created["id"]
    assert updated_pending.json()["answer"] == "Remote preferred"
    assert updated_pending.json()["approval_status"] == "pending"

    # Approve, then update -> creates a NEW pending revision, preserving approved row!
    assert (
        client.post(
            f"/api/answers/{created['id']}/approve",
            json={"candidate_id": c1_id},
        ).status_code
        == 200
    )

    revised = client.patch(
        f"/api/answers/{created['id']}",
        json={"candidate_id": c1_id, "answer": "Fully remote only"},
    )
    assert revised.status_code == 200
    rev_payload = revised.json()
    assert rev_payload["id"] != created["id"]
    assert rev_payload["approval_status"] == "pending"
    assert rev_payload["superseded_answer_id"] == created["id"]
    assert rev_payload["answer"] == "Fully remote only"

    # Repeating the identical revision must be rejected (no duplicate pending revisions).
    duplicate_rev = client.patch(
        f"/api/answers/{created['id']}",
        json={"candidate_id": c1_id, "answer": "  fully remote only "},
    )
    assert duplicate_rev.status_code == 409

    # Original approved record must remain completely unchanged.
    with answer_env["session_factory"]() as db:
        original = db.get(ApplicationAnswer, uuid.UUID(created["id"]))
        assert original is not None
        assert original.approval_status is ApprovalStatus.APPROVED
        assert original.answer == "Remote preferred"

    # Reject revision -> immutable, preserved in history.
    assert (
        client.post(
            f"/api/answers/{rev_payload['id']}/reject",
            json={"candidate_id": c1_id},
        ).status_code
        == 200
    )
    assert (
        client.patch(
            f"/api/answers/{rev_payload['id']}",
            json={"candidate_id": c1_id, "answer": "Edit after reject"},
        ).status_code
        == 409
    )
    assert (
        client.post(
            f"/api/answers/{rev_payload['id']}/approve",
            json={"candidate_id": c1_id},
        ).status_code
        == 409
    )


def test_cross_candidate_ownership_enforced(answer_env):
    client = answer_env["client"]
    c1_id = str(answer_env["c1_id"])
    c2_id = str(answer_env["c2_id"])

    ans = client.post(
        "/api/answers",
        json={
            "candidate_id": c1_id,
            "question": "Years of Python experience?",
            "answer": "6 years",
            "category": "technical_skills",
        },
    ).json()

    # Candidate 2 cannot update, approve, or reject Candidate 1's answer.
    assert (
        client.patch(
            f"/api/answers/{ans['id']}",
            json={"candidate_id": c2_id, "answer": "Tampered"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/answers/{ans['id']}/approve",
            json={"candidate_id": c2_id},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/answers/{ans['id']}/reject",
            json={"candidate_id": c2_id},
        ).status_code
        == 404
    )
