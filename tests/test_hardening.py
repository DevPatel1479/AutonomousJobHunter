import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.models import CandidateMemory, ResumeVersion
from app.services.malware_scan import (
    MalwareDetectedError,
    MalwareScannerUnavailableError,
    scan_bytes_for_malware,
)
from app.services.resume_extraction import DocumentCorruptedError, extract_text_from_file
from tests.auth_helpers import make_test_settings, seed_owned_candidate

DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


def _make_pdf(label: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), label)
    data = doc.tobytes()
    doc.close()
    return data


def _make_many_entry_zip(entry_count: int = 1005) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<w:document/>")
        for i in range(entry_count):
            zf.writestr(f"extra/f{i}.txt", "x")
    return buf.getvalue()


@pytest.fixture()
def hardening_env(tmp_path: Path):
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
    settings = make_test_settings(
        upload_dir=str(upload_dir),
        rate_limit_enabled=True,
        rate_limit_window_seconds=60,
        rate_limit_register_per_window=2,
        rate_limit_login_per_window=2,
        rate_limit_resume_per_window=3,
    )

    def _override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_settings] = lambda: settings

    with session_factory() as db:
        _, candidate, headers = seed_owned_candidate(
            db,
            settings,
            full_name="Ada Lovelace",
            email="ada@example.com",
        )
        db.commit()
        candidate_id = candidate.id

    with TestClient(app) as client:
        yield {
            "client": client,
            "session_factory": session_factory,
            "settings": settings,
            "upload_dir": upload_dir,
            "candidate_id": candidate_id,
            "headers": headers,
        }

    app.dependency_overrides.clear()
    engine.dispose()


def test_production_config_fails_closed():
    valid_prod = {
        "_env_file": None,
        "environment": "production",
        "debug": False,
        "jwt_secret_key": "a" * 40,
        "cors_origins": ["https://app.example.com"],
        "database_url": "postgresql://u:p@host/db?sslmode=require",
    }
    assert Settings(**valid_prod).environment == "production"

    with pytest.raises(ValueError, match="DEBUG"):
        Settings(**{**valid_prod, "debug": True})

    with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
        Settings(**{**valid_prod, "jwt_secret_key": "REPLACE_WITH_" + "x" * 30})

    with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
        Settings(**{**valid_prod, "jwt_secret_key": "too-short"})

    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Settings(**{**valid_prod, "cors_origins": ["*"]})

    with pytest.raises(ValueError, match="DATABASE_URL"):
        Settings(**{**valid_prod, "database_url": ""})


def test_request_id_header_and_error_payload(hardening_env):
    client = hardening_env["client"]

    ok = client.get("/health", headers={"X-Request-ID": "trace-abc-123"})
    assert ok.headers["X-Request-ID"] == "trace-abc-123"

    # Unsafe incoming request ID is replaced cleanly.
    unsafe = client.get("/health", headers={"X-Request-ID": "bad id with spaces;rm"})
    assert unsafe.headers["X-Request-ID"] != "bad id with spaces;rm"
    assert len(unsafe.headers["X-Request-ID"]) == 32

    err = client.get("/api/auth/me", headers={"X-Request-ID": "err-trace-1"})
    assert err.status_code == 401
    assert err.headers["X-Request-ID"] == "err-trace-1"
    assert err.json()["request_id"] == "err-trace-1"
    assert err.json()["error_code"] == "unauthorized"


def test_rate_limiting_returns_429_with_retry_after(hardening_env):
    client = hardening_env["client"]

    # Register limit is 2 per window.
    assert (
        client.post(
            "/api/auth/register",
            json={"email": "u1@example.com", "password": "StrongPassword!1"},
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/api/auth/register",
            json={"email": "u2@example.com", "password": "StrongPassword!1"},
        ).status_code
        == 201
    )
    limited = client.post(
        "/api/auth/register",
        json={"email": "u3@example.com", "password": "StrongPassword!1"},
    )
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.json()["error_code"] == "rate_limited"

    # Login limit is 2 per window.
    for _ in range(2):
        assert (
            client.post(
                "/api/auth/login",
                json={"email": "u1@example.com", "password": "wrong"},
            ).status_code
            == 401
        )
    login_limited = client.post(
        "/api/auth/login",
        json={"email": "u1@example.com", "password": "wrong"},
    )
    assert login_limited.status_code == 429
    assert login_limited.json()["error_code"] == "rate_limited"


def test_pagination_on_memories_and_answers(hardening_env):
    client = hardening_env["client"]
    cid = hardening_env["candidate_id"]
    headers = hardening_env["headers"]

    with hardening_env["session_factory"]() as db:
        for i in range(5):
            db.add(
                CandidateMemory(
                    candidate_id=cid,
                    category="skills",
                    memory_key=f"skill_{i}",
                    value=f"Skill {i}",
                    source_type="user_input",
                    confidence=1.0,
                    approval_status="approved",
                )
            )
        db.commit()

    page1 = client.get(
        f"/api/memories/candidates/{cid}",
        headers=headers,
        params={"limit": 2, "offset": 0},
    )
    page2 = client.get(
        f"/api/memories/candidates/{cid}",
        headers=headers,
        params={"limit": 2, "offset": 2},
    )
    assert page1.status_code == 200 and len(page1.json()) == 2
    assert page2.status_code == 200 and len(page2.json()) == 2
    assert {m["id"] for m in page1.json()}.isdisjoint(
        {m["id"] for m in page2.json()}
    )
    # Bounds check
    assert (
        client.get(
            f"/api/memories/candidates/{cid}",
            headers=headers,
            params={"limit": 501},
        ).status_code
        == 422
    )

    for i in range(4):
        resp = client.post(
            "/api/answers",
            headers=headers,
            json={
                "candidate_id": str(cid),
                "question": f"Custom question number {i}?",
                "answer": f"Answer {i}",
                "category": "custom_questions",
            },
        )
        assert resp.status_code == 201

    ap1 = client.get(
        f"/api/answers/candidates/{cid}",
        headers=headers,
        params={"limit": 2, "offset": 0},
    )
    ap2 = client.get(
        f"/api/answers/candidates/{cid}",
        headers=headers,
        params={"limit": 2, "offset": 2},
    )
    assert ap1.status_code == 200 and len(ap1.json()) == 2
    assert ap2.status_code == 200 and len(ap2.json()) == 2
    assert {a["id"] for a in ap1.json()}.isdisjoint({a["id"] for a in ap2.json()})
    assert (
        client.get(
            f"/api/answers/candidates/{cid}",
            headers=headers,
            params={"limit": 0},
        ).status_code
        == 422
    )


def test_clamav_scanner_honest_states_and_fail_closed():
    disabled = make_test_settings(clamav_enabled=False)
    assert scan_bytes_for_malware(b"hello", disabled) == "not_scanned"

    enabled = make_test_settings(clamav_enabled=True, clamav_host="127.0.0.1", clamav_port=3310)

    def _mock_conn(reply: bytes):
        sock = MagicMock()
        sock.__enter__.return_value = sock
        sock.recv.side_effect = [reply, b""]
        return sock

    with patch("app.services.malware_scan.socket.create_connection", return_value=_mock_conn(b"stream: OK\0")):
        assert scan_bytes_for_malware(b"hello", enabled) == "clean"

    with patch("app.services.malware_scan.socket.create_connection", return_value=_mock_conn(b"stream: Eicar-Test-Signature FOUND\0")):
        with pytest.raises(MalwareDetectedError):
            scan_bytes_for_malware(b"infected", enabled)

    with patch("app.services.malware_scan.socket.create_connection", side_effect=OSError("refused")):
        with pytest.raises(MalwareScannerUnavailableError):
            scan_bytes_for_malware(b"hello", enabled)


def test_zip_entry_bomb_rejected_on_upload_and_extraction(hardening_env, tmp_path: Path):
    client = hardening_env["client"]
    cid = str(hardening_env["candidate_id"])
    headers = hardening_env["headers"]
    bomb_bytes = _make_many_entry_zip(1005)

    resp = client.post(
        "/api/resumes/upload",
        headers=headers,
        data={"candidate_id": cid},
        files={"file": ("bomb.docx", bomb_bytes, DOCX_MIME)},
    )
    assert resp.status_code == 400

    bomb_path = tmp_path / "bomb.docx"
    bomb_path.write_bytes(bomb_bytes)
    with pytest.raises(DocumentCorruptedError):
        extract_text_from_file(bomb_path, mime_type=DOCX_MIME)


def test_concurrent_uploads_preserve_unique_versions_and_files(tmp_path: Path):
    # Use a file-backed SQLite DB so each thread gets its own connection (not StaticPool).
    db_path = tmp_path / "concurrent.db"
    upload_dir = tmp_path / "concurrent_uploads"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 15},
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record):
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
    settings = make_test_settings(
        database_url=f"sqlite:///{db_path}",
        upload_dir=str(upload_dir),
        rate_limit_enabled=False,
    )

    def _override_db():
        db = sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: settings

    try:
        with sf() as db:
            _, candidate, headers = seed_owned_candidate(
                db,
                settings,
                full_name="Ada Lovelace",
                email="concurrent@example.com",
            )
            db.commit()
            cid = str(candidate.id)

        pdf_a = _make_pdf("Resume Concurrent A")
        pdf_b = _make_pdf("Resume Concurrent B")

        def _upload(name: str, data: bytes) -> int:
            with TestClient(app) as c:
                r = c.post(
                    "/api/resumes/upload",
                    headers=headers,
                    data={"candidate_id": cid},
                    files={"file": (name, data, "application/pdf")},
                )
                return r.status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            statuses = list(
                pool.map(lambda args: _upload(*args), [("a.pdf", pdf_a), ("b.pdf", pdf_b)])
            )

        # Every succeeded upload must produce a unique version_number; conflicts return 409 cleanly.
        assert all(code in {201, 409} for code in statuses)
        succeeded = statuses.count(201)
        assert succeeded >= 1

        with sf() as db:
            rows = db.scalars(select(ResumeVersion)).all()
            assert len(rows) == succeeded
            version_numbers = [r.version_number for r in rows]
            assert len(version_numbers) == len(set(version_numbers))

        stored = [p for p in upload_dir.rglob("*") if p.is_file()]
        assert len(stored) == succeeded
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
