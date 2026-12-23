import uuid
from datetime import timedelta
from unittest.mock import patch

import jwt
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings, get_settings
from app.core.security import create_access_token
from app.db.base import Base
from app.db.session import get_db
from app.main import app, create_app
from app.models import Candidate, User
from tests.auth_helpers import TEST_JWT_SECRET, make_test_settings


def _make_pdf(text: str = "Ada Lovelace\nBackend Engineer\nada@example.com") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in text.split("\n"):
        page.insert_text((72, y), line)
        y += 18
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def auth_env(tmp_path):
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
    settings = make_test_settings(upload_dir=str(upload_dir))

    def _override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_settings] = lambda: settings

    with TestClient(app) as client:
        yield {
            "client": client,
            "session_factory": session_factory,
            "settings": settings,
            "upload_dir": upload_dir,
        }

    app.dependency_overrides.clear()
    engine.dispose()


def _register_and_login(
    client: TestClient,
    email: str,
    password: str = "SecurePass!2026",
) -> tuple[dict, dict[str, str]]:
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": password},
    )
    assert reg.status_code == 201
    login = client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    return reg.json(), {"Authorization": f"Bearer {token}"}


def test_register_hashes_password_and_prevents_duplicates(auth_env):
    client = auth_env["client"]
    plain = "SuperSecret!99"

    r1 = client.post(
        "/api/auth/register",
        json={"email": "  Ada@Example.com ", "password": plain},
    )
    assert r1.status_code == 201
    body = r1.json()
    assert body["email"] == "ada@example.com"
    assert "hashed_password" not in body
    assert "password" not in body
    assert body["candidate_id"] is None

    with auth_env["session_factory"]() as db:
        user = db.scalar(select(User).where(User.email == "ada@example.com"))
        assert user is not None
        assert user.hashed_password != plain
        assert user.hashed_password.startswith("$argon2")

    # Duplicate email (different casing) -> 409
    dup = client.post(
        "/api/auth/register",
        json={"email": "ADA@example.com", "password": plain},
    )
    assert dup.status_code == 409

    # Short password -> 422
    weak = client.post(
        "/api/auth/register",
        json={"email": "weak@example.com", "password": "short"},
    )
    assert weak.status_code == 422


def test_login_and_invalid_credentials_return_uniform_401(auth_env):
    client = auth_env["client"]
    client.post(
        "/api/auth/register",
        json={"email": "login@example.com", "password": "CorrectPassword!1"},
    )

    ok = client.post(
        "/api/auth/login",
        json={"email": "LOGIN@example.com", "password": "CorrectPassword!1"},
    )
    assert ok.status_code == 200
    assert ok.json()["token_type"] == "bearer"
    assert ok.json()["expires_in"] > 0

    wrong_pw = client.post(
        "/api/auth/login",
        json={"email": "login@example.com", "password": "WrongPassword!1"},
    )
    unknown_email = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "WrongPassword!1"},
    )
    assert wrong_pw.status_code == 401
    assert unknown_email.status_code == 401
    assert wrong_pw.json()["detail"] == unknown_email.json()["detail"]

    # Disabled user cannot log in or use existing token
    with auth_env["session_factory"]() as db:
        user = db.scalar(select(User).where(User.email == "login@example.com"))
        user.is_active = False
        db.commit()

    disabled_login = client.post(
        "/api/auth/login",
        json={"email": "login@example.com", "password": "CorrectPassword!1"},
    )
    assert disabled_login.status_code == 401

    disabled_me = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {ok.json()['access_token']}"},
    )
    assert disabled_me.status_code == 401


def test_missing_invalid_expired_and_wrong_type_jwts_rejected(auth_env):
    client = auth_env["client"]
    user_data, headers = _register_and_login(client, "jwt@example.com")
    user_id = uuid.UUID(user_data["id"])

    # Valid token works
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["id"] == user_data["id"]

    # Missing header -> 401
    assert client.get("/api/auth/me").status_code == 401

    # Malformed token -> 401
    assert (
        client.get("/api/auth/me", headers={"Authorization": "Bearer not-a-jwt"}).status_code
        == 401
    )

    # Wrong signature -> 401
    bad_sig = jwt.encode(
        {"sub": str(user_id), "type": "access", "iat": 1, "exp": 9999999999},
        "different-secret-key-at-least-32-characters",
        algorithm="HS256",
    )
    assert (
        client.get("/api/auth/me", headers={"Authorization": f"Bearer {bad_sig}"}).status_code
        == 401
    )

    # Expired token -> 401
    expired, _ = create_access_token(
        user_id,
        auth_env["settings"],
        expires_delta=timedelta(seconds=-10),
    )
    assert (
        client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code
        == 401
    )

    # Wrong token type -> 401
    wrong_type = jwt.encode(
        {"sub": str(user_id), "type": "refresh", "iat": 1, "exp": 9999999999},
        TEST_JWT_SECRET,
        algorithm="HS256",
    )
    assert (
        client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {wrong_type}"}
        ).status_code
        == 401
    )


def test_candidate_creation_uniqueness_and_rollback(auth_env):
    client = auth_env["client"]
    _, headers_1 = _register_and_login(client, "owner1@example.com")
    _, headers_2 = _register_and_login(client, "owner2@example.com")

    # Missing candidate before creation -> 404
    assert client.get("/api/candidates/me", headers=headers_1).status_code == 404

    created = client.post(
        "/api/candidates",
        headers=headers_1,
        json={"full_name": "Ada Lovelace", "email": "ada.cand@example.com"},
    )
    assert created.status_code == 201
    c1_id = created.json()["id"]

    # Same user cannot create a second candidate profile -> 409
    second_for_same_user = client.post(
        "/api/candidates",
        headers=headers_1,
        json={"full_name": "Ada Two", "email": "ada2@example.com"},
    )
    assert second_for_same_user.status_code == 409

    # Different user cannot reuse same candidate email -> 409
    dup_email = client.post(
        "/api/candidates",
        headers=headers_2,
        json={"full_name": "Other User", "email": "ADA.cand@example.com"},
    )
    assert dup_email.status_code == 409

    # GET /api/candidates/me returns user's own consolidated profile
    mine = client.get("/api/candidates/me", headers=headers_1)
    assert mine.status_code == 200
    assert mine.json()["candidate"]["id"] == c1_id

    # Transaction rollback on candidate creation failure
    with patch.object(
        Session,
        "commit",
        side_effect=OperationalError("INSERT", {}, Exception("simulated DB down")),
    ):
        failed = client.post(
            "/api/candidates",
            headers=headers_2,
            json={"full_name": "Rollback Test", "email": "rollback@example.com"},
        )
    assert failed.status_code == 500
    assert "simulated DB down" not in failed.text
    with auth_env["session_factory"]() as db:
        assert (
            db.scalar(select(Candidate).where(Candidate.email == "rollback@example.com"))
            is None
        )


def test_cross_user_authorization_and_unauthenticated_access_blocked(auth_env):
    client = auth_env["client"]
    _, headers_a = _register_and_login(client, "alice@example.com")
    _, headers_b = _register_and_login(client, "bob@example.com")

    cand_a = client.post(
        "/api/candidates",
        headers=headers_a,
        json={"full_name": "Alice Smith", "email": "alice.c@example.com"},
    ).json()
    cand_a_id = cand_a["id"]

    # Alice processes a resume and creates an application answer
    proc = client.post(
        f"/api/candidates/{cand_a_id}/resumes/process",
        headers=headers_a,
        files={"file": ("alice.pdf", _make_pdf(), "application/pdf")},
    )
    assert proc.status_code == 201
    rv_a_id = proc.json()["resume"]["id"]
    mem_a_id = proc.json()["created_memories"][0]["id"]

    ans_a = client.post(
        "/api/answers",
        headers=headers_a,
        json={
            "candidate_id": cand_a_id,
            "question": "What is your notice period?",
            "answer": "30 days",
            "category": "notice_period",
        },
    ).json()
    ans_a_id = ans_a["id"]

    # Unauthenticated calls -> 401
    assert client.get("/api/candidates/me").status_code == 401
    assert client.get(f"/api/candidates/{cand_a_id}/profile").status_code == 401
    assert client.post(f"/api/resumes/{rv_a_id}/extract").status_code == 401
    assert client.get(f"/api/memories/candidates/{cand_a_id}").status_code == 401
    assert client.get(f"/api/answers/candidates/{cand_a_id}").status_code == 401

    # Bob cannot access ANY of Alice's resources -> 403
    assert client.get(f"/api/candidates/{cand_a_id}/profile", headers=headers_b).status_code == 403
    assert (
        client.post(
            f"/api/candidates/{cand_a_id}/resumes/process",
            headers=headers_b,
            files={"file": ("evil.pdf", _make_pdf("Evil"), "application/pdf")},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/resumes/upload",
            headers=headers_b,
            data={"candidate_id": cand_a_id},
            files={"file": ("evil.pdf", _make_pdf("Evil"), "application/pdf")},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/resumes/compare",
            headers=headers_b,
            params={"base_version_id": rv_a_id, "target_version_id": rv_a_id},
        ).status_code
        == 403
    )
    assert client.post(f"/api/resumes/{rv_a_id}/extract", headers=headers_b).status_code == 403
    assert (
        client.post(f"/api/resumes/{rv_a_id}/extract-profile", headers=headers_b).status_code
        == 403
    )
    assert client.post(f"/api/memories/propose/{rv_a_id}", headers=headers_b).status_code == 403
    assert client.get(f"/api/memories/candidates/{cand_a_id}", headers=headers_b).status_code == 403
    assert (
        client.get(f"/api/memories/candidates/{cand_a_id}/conflicts", headers=headers_b).status_code
        == 403
    )
    assert client.post(f"/api/memories/{mem_a_id}/approve", headers=headers_b).status_code == 403
    assert client.post(f"/api/memories/{mem_a_id}/reject", headers=headers_b).status_code == 403
    assert (
        client.post(
            f"/api/candidates/{cand_a_id}/memories/{mem_a_id}/approve",
            headers=headers_b,
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/answers",
            headers=headers_b,
            json={
                "candidate_id": cand_a_id,
                "question": "Spoof?",
                "answer": "No",
                "category": "custom_questions",
            },
        ).status_code
        == 403
    )
    assert client.get(f"/api/answers/candidates/{cand_a_id}", headers=headers_b).status_code == 403
    assert (
        client.get(
            f"/api/answers/candidates/{cand_a_id}/search",
            headers=headers_b,
            params={"question": "notice period"},
        ).status_code
        == 403
    )
    assert (
        client.patch(
            f"/api/answers/{ans_a_id}",
            headers=headers_b,
            json={"candidate_id": cand_a_id, "answer": "Tampered"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/answers/{ans_a_id}/approve",
            headers=headers_b,
            json={"candidate_id": cand_a_id},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/answers/{ans_a_id}/reject",
            headers=headers_b,
            json={"candidate_id": cand_a_id},
        ).status_code
        == 403
    )


def test_production_debug_guard_and_global_exception_handler():
    with pytest.raises(ValueError, match="DEBUG must be disabled"):
        Settings(_env_file=None, environment="production", debug=True)

    with patch("app.main.get_settings", return_value=make_test_settings(debug=False)):
        test_app = create_app()

        @test_app.get("/_boom")
        def _boom():
            raise RuntimeError("sensitive internal stack secret")

        with TestClient(test_app, raise_server_exceptions=False) as client:
            resp = client.get("/_boom")

        assert resp.status_code == 500
        body = resp.json()
        assert body["detail"] == "An internal server error occurred."
        assert body["error_code"] == "internal_error"
        assert "request_id" in body
        assert "sensitive internal stack secret" not in resp.text


def test_legacy_unowned_candidate_cannot_be_accessed_by_regular_user(auth_env):
    client = auth_env["client"]
    _, headers_user = _register_and_login(client, "regular@example.com")

    with auth_env["session_factory"]() as db:
        legacy = Candidate(
            user_id=None,
            full_name="Legacy Candidate",
            email="legacy@example.com",
        )
        db.add(legacy)
        db.commit()
        legacy_id = legacy.id

    resp = client.get(f"/api/candidates/{legacy_id}/profile", headers=headers_user)
    assert resp.status_code == 403
    assert "Legacy Candidate" not in resp.text


def test_placeholder_jwt_secret_rejected():
    from app.core.security import SecurityConfigurationError

    placeholder_settings = make_test_settings(
        jwt_secret_key="REPLACE_WITH_AT_LEAST_32_CHAR_RANDOM_SECRET"
    )
    with pytest.raises(SecurityConfigurationError):
        create_access_token(uuid.uuid4(), placeholder_settings)
