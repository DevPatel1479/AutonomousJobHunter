import hashlib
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
from app.models import ResumeVersion
from tests.auth_helpers import make_test_settings, seed_owned_candidate

PDF_MIME = "application/pdf"
DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


def _make_pdf_bytes(text: str = "Ada Lovelace - Backend Engineer") -> bytes:
    """Create a real, valid single-page PDF document in memory."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_docx_bytes(text: str = "Ada Lovelace - Systems Engineer") -> bytes:
    """Create a real, valid DOCX document in memory."""
    doc = Document()
    doc.add_paragraph(text)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


@pytest.fixture()
def upload_env(tmp_path: Path):
    """Provide isolated SQLite DB, temp upload dir, TestClient, and a seeded candidate."""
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

    def _override_get_settings():
        return test_settings

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_settings] = _override_get_settings

    with session_factory() as seed_session:
        _, candidate, headers = seed_owned_candidate(
            seed_session,
            test_settings,
            full_name="Ada Lovelace",
            email="ada@example.com",
        )
        seed_session.commit()
        candidate_id = candidate.id

    with TestClient(app, headers=headers) as client:
        yield {
            "client": client,
            "session_factory": session_factory,
            "upload_dir": upload_dir,
            "settings": test_settings,
            "candidate_id": candidate_id,
        }

    app.dependency_overrides.clear()
    engine.dispose()


def _stored_files(upload_dir: Path) -> list[Path]:
    if not upload_dir.exists():
        return []
    return [path for path in upload_dir.rglob("*") if path.is_file()]


def test_valid_pdf_upload(upload_env):
    client = upload_env["client"]
    candidate_id = upload_env["candidate_id"]
    upload_dir = upload_env["upload_dir"]
    content = _make_pdf_bytes("PDF Resume v1")

    response = client.post(
        "/api/resumes/upload",
        data={"candidate_id": str(candidate_id)},
        files={"file": ("my_resume.pdf", content, PDF_MIME)},
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["candidate_id"] == str(candidate_id)
    assert payload["version_number"] == 1
    assert payload["original_filename"] == "my_resume.pdf"
    assert payload["mime_type"] == PDF_MIME
    assert payload["file_hash"] == hashlib.sha256(content).hexdigest()
    assert payload["is_active"] is True
    assert "storage_path" not in payload
    assert str(upload_dir) not in response.text

    files = _stored_files(upload_dir)
    assert len(files) == 1
    assert files[0].name != "my_resume.pdf"
    assert files[0].suffix == ".pdf"
    assert files[0].read_bytes() == content

    with upload_env["session_factory"]() as db:
        record = db.get(ResumeVersion, uuid.UUID(payload["id"]))
        assert record is not None
        assert record.raw_text == ""
        assert record.structured_data is None
        assert record.storage_path is not None
        assert not Path(record.storage_path).is_absolute()


def test_valid_docx_upload(upload_env):
    client = upload_env["client"]
    candidate_id = upload_env["candidate_id"]
    upload_dir = upload_env["upload_dir"]
    content = _make_docx_bytes("DOCX Resume v1")

    response = client.post(
        "/api/resumes/upload",
        data={"candidate_id": str(candidate_id)},
        files={"file": ("backend_cv.docx", content, DOCX_MIME)},
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["version_number"] == 1
    assert payload["mime_type"] == DOCX_MIME
    assert payload["file_hash"] == hashlib.sha256(content).hexdigest()

    files = _stored_files(upload_dir)
    assert len(files) == 1
    assert files[0].suffix == ".docx"
    assert files[0].read_bytes() == content


def test_invalid_extension_rejected(upload_env):
    client = upload_env["client"]
    response = client.post(
        "/api/resumes/upload",
        data={"candidate_id": str(upload_env["candidate_id"])},
        files={"file": ("resume.txt", b"plain text resume", "text/plain")},
    )

    assert response.status_code == 415
    assert _stored_files(upload_env["upload_dir"]) == []


def test_mime_type_mismatch_rejected(upload_env):
    client = upload_env["client"]
    response = client.post(
        "/api/resumes/upload",
        data={"candidate_id": str(upload_env["candidate_id"])},
        files={"file": ("resume.pdf", _make_pdf_bytes(), "text/plain")},
    )

    assert response.status_code == 415
    assert _stored_files(upload_env["upload_dir"]) == []


def test_spoofed_file_content_rejected(upload_env):
    client = upload_env["client"]
    candidate_id = str(upload_env["candidate_id"])

    fake_pdf = client.post(
        "/api/resumes/upload",
        data={"candidate_id": candidate_id},
        files={"file": ("fake.pdf", b"not really a pdf", PDF_MIME)},
    )
    assert fake_pdf.status_code == 400

    fake_docx = client.post(
        "/api/resumes/upload",
        data={"candidate_id": candidate_id},
        files={"file": ("fake.docx", b"not really a docx", DOCX_MIME)},
    )
    assert fake_docx.status_code == 400

    assert _stored_files(upload_env["upload_dir"]) == []


def test_path_traversal_filename_is_sanitized(upload_env):
    client = upload_env["client"]
    upload_dir = upload_env["upload_dir"]
    content = _make_pdf_bytes("Traversal test")

    response = client.post(
        "/api/resumes/upload",
        data={"candidate_id": str(upload_env["candidate_id"])},
        files={"file": ("../../etc/passwd/cv.pdf", content, PDF_MIME)},
    )

    assert response.status_code == 201
    assert response.json()["original_filename"] == "cv.pdf"

    files = _stored_files(upload_dir)
    assert len(files) == 1
    assert files[0].resolve().is_relative_to(upload_dir.resolve())


def test_missing_candidate_rejected(upload_env):
    client = upload_env["client"]
    unknown_id = uuid.uuid4()

    response = client.post(
        "/api/resumes/upload",
        data={"candidate_id": str(unknown_id)},
        files={"file": ("cv.pdf", _make_pdf_bytes(), PDF_MIME)},
    )

    assert response.status_code == 404
    assert _stored_files(upload_env["upload_dir"]) == []


def test_empty_file_rejected(upload_env):
    client = upload_env["client"]

    response = client.post(
        "/api/resumes/upload",
        data={"candidate_id": str(upload_env["candidate_id"])},
        files={"file": ("empty.pdf", b"", PDF_MIME)},
    )

    assert response.status_code == 400
    assert _stored_files(upload_env["upload_dir"]) == []


def test_oversized_file_rejected(upload_env):
    client = upload_env["client"]
    # Lower the limit to test oversized handling without allocating huge payloads.
    upload_env["settings"].max_upload_size_bytes = 128
    large_pdf = _make_pdf_bytes("A" * 500)
    assert len(large_pdf) > 128

    response = client.post(
        "/api/resumes/upload",
        data={"candidate_id": str(upload_env["candidate_id"])},
        files={"file": ("huge.pdf", large_pdf, PDF_MIME)},
    )

    assert response.status_code == 413
    assert _stored_files(upload_env["upload_dir"]) == []


def test_duplicate_upload_rejected(upload_env):
    client = upload_env["client"]
    candidate_id = str(upload_env["candidate_id"])
    content = _make_pdf_bytes("Unique Resume Content")

    first = client.post(
        "/api/resumes/upload",
        data={"candidate_id": candidate_id},
        files={"file": ("first_name.pdf", content, PDF_MIME)},
    )
    assert first.status_code == 201

    second = client.post(
        "/api/resumes/upload",
        data={"candidate_id": candidate_id},
        files={"file": ("different_name.pdf", content, PDF_MIME)},
    )
    assert second.status_code == 409
    assert len(_stored_files(upload_env["upload_dir"])) == 1


def test_version_numbering_and_previous_versions_preserved(upload_env):
    client = upload_env["client"]
    candidate_id = upload_env["candidate_id"]
    upload_dir = upload_env["upload_dir"]

    pdf_v1 = _make_pdf_bytes("Version 1 PDF")
    docx_v2 = _make_docx_bytes("Version 2 DOCX")

    r1 = client.post(
        "/api/resumes/upload",
        data={"candidate_id": str(candidate_id)},
        files={"file": ("resume.pdf", pdf_v1, PDF_MIME)},
    )
    r2 = client.post(
        "/api/resumes/upload",
        data={"candidate_id": str(candidate_id)},
        files={"file": ("resume.docx", docx_v2, DOCX_MIME)},
    )

    assert r1.status_code == 201
    assert r2.status_code == 201
    assert r1.json()["version_number"] == 1
    assert r2.json()["version_number"] == 2
    assert r2.json()["is_active"] is True

    files = _stored_files(upload_dir)
    assert len(files) == 2
    contents_on_disk = {f.read_bytes() for f in files}
    assert contents_on_disk == {pdf_v1, docx_v2}

    with upload_env["session_factory"]() as db:
        versions = db.scalars(
            select(ResumeVersion)
            .where(ResumeVersion.candidate_id == candidate_id)
            .order_by(ResumeVersion.version_number.asc())
        ).all()
        assert len(versions) == 2
        assert versions[0].version_number == 1
        assert versions[0].is_active is False
        assert versions[1].version_number == 2
        assert versions[1].is_active is True
        assert versions[0].storage_path != versions[1].storage_path


def test_database_failure_cleans_up_orphan_file(upload_env):
    client = upload_env["client"]
    upload_dir = upload_env["upload_dir"]
    content = _make_pdf_bytes("DB failure test")

    with patch.object(
        Session,
        "commit",
        side_effect=OperationalError("INSERT", {}, Exception("simulated DB failure")),
    ):
        response = client.post(
            "/api/resumes/upload",
            data={"candidate_id": str(upload_env["candidate_id"])},
            files={"file": ("cv.pdf", content, PDF_MIME)},
        )

    assert response.status_code == 500
    assert "simulated DB failure" not in response.text
    assert _stored_files(upload_dir) == []

    with upload_env["session_factory"]() as db:
        assert db.scalars(select(ResumeVersion)).all() == []
