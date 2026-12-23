import io
import uuid
from pathlib import Path

import pymupdf
import pytest
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.models import ResumeVersion
from tests.auth_helpers import make_test_settings, seed_owned_candidate
from app.services.resume_extraction import (
    DOCX_MIME,
    PDF_MIME,
    DocumentEmptyError,
    InvalidStoragePathError,
    StoredFileMissingError,
    UnsupportedDocumentError,
    extract_text_from_file,
    normalize_extracted_text,
    resolve_stored_resume_path,
)


def _build_pdf(lines: list[str]) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line)
        y += 18
    data = doc.tobytes()
    doc.close()
    return data


def _build_docx(
    paragraphs: list[str],
    *,
    header: str | None = None,
    table_rows: list[list[str]] | None = None,
    bullet_items: list[str] | None = None,
) -> bytes:
    doc = Document()
    if header:
        doc.sections[0].header.paragraphs[0].text = header
    for text in paragraphs:
        doc.add_paragraph(text)
    if bullet_items:
        for item in bullet_items:
            p = doc.add_paragraph(item)
            p_pr = p._p.get_or_add_pPr()
            num_pr = OxmlElement("w:numPr")
            ilvl = OxmlElement("w:ilvl")
            ilvl.set(qn("w:val"), "0")
            num_id = OxmlElement("w:numId")
            num_id.set(qn("w:val"), "1")
            num_pr.append(ilvl)
            num_pr.append(num_id)
            p_pr.append(num_pr)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture()
def extraction_env(tmp_path: Path):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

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

    test_settings = make_test_settings(upload_dir=str(upload_dir))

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
            full_name="Grace Hopper",
            email="grace@example.com",
        )
        db.commit()
        candidate_id = candidate.id

    with TestClient(app, headers=headers) as client:
        yield {
            "client": client,
            "session_factory": session_factory,
            "upload_dir": upload_dir,
            "candidate_id": candidate_id,
        }

    app.dependency_overrides.clear()
    engine.dispose()


def _seed_stored_resume(
    env: dict,
    *,
    filename: str,
    content: bytes,
    mime_type: str,
    version_number: int = 1,
    original_filename: str = "resume.pdf",
    raw_text: str = "",
    is_active: bool = True,
) -> tuple[uuid.UUID, Path]:
    candidate_dir = env["upload_dir"] / str(env["candidate_id"])
    candidate_dir.mkdir(parents=True, exist_ok=True)
    file_path = candidate_dir / filename
    file_path.write_bytes(content)
    rel_path = f"{env['candidate_id']}/{filename}"

    with env["session_factory"]() as db:
        rv = ResumeVersion(
            candidate_id=env["candidate_id"],
            version_number=version_number,
            original_filename=original_filename,
            mime_type=mime_type,
            storage_path=rel_path,
            file_hash=f"{version_number:064d}",
            raw_text=raw_text,
            structured_data=None,
            is_active=is_active,
        )
        db.add(rv)
        db.commit()
        return rv.id, file_path


def test_whitespace_normalization_preserves_structure():
    raw = (
        "  EXPERIENCE\u200b   \r\n"
        "\r\n\r\n\r\n"
        "Senior Engineer\t\t2021 - 2024\u00a0\n"
        "  •   Built\tAPIs with FastAPI  \n"
        "\uf0b7 Led   PostgreSQL migrations\n"
        "  ▪ Mentored 4 engineers\n\n\n"
        "EDUCATION\n"
        "B.S. Computer Science   (2016 - 2020)  "
    )
    normalized = normalize_extracted_text(raw)

    assert normalized == (
        "EXPERIENCE\n\n"
        "Senior Engineer 2021 - 2024\n"
        "- Built APIs with FastAPI\n"
        "- Led PostgreSQL migrations\n"
        "- Mentored 4 engineers\n\n"
        "EDUCATION\n"
        "B.S. Computer Science (2016 - 2020)"
    )


def test_pdf_text_extraction_via_service_and_api(extraction_env):
    pdf_bytes = _build_pdf(
        [
            "EXPERIENCE",
            "Backend Engineer | 2022 - 2025",
            "• Designed FastAPI microservices",
            "• Optimized PostgreSQL queries",
        ]
    )
    rv_id, file_path = _seed_stored_resume(
        extraction_env,
        filename=f"{uuid.uuid4().hex}.pdf",
        content=pdf_bytes,
        mime_type=PDF_MIME,
        original_filename="grace.pdf",
    )

    # Pure service test
    extracted = extract_text_from_file(file_path, mime_type=PDF_MIME)
    assert "EXPERIENCE" in extracted
    assert "2022 - 2025" in extracted
    assert "- Designed FastAPI microservices" in extracted

    # API endpoint + DB persistence test
    response = extraction_env["client"].post(f"/api/resumes/{rv_id}/extract")
    assert response.status_code == 200
    payload = response.json()
    assert payload["resume_version_id"] == str(rv_id)
    assert payload["candidate_id"] == str(extraction_env["candidate_id"])
    assert payload["version_number"] == 1
    assert payload["extraction_status"] == "completed"
    assert payload["character_count"] == len(payload["raw_text"])
    assert payload["word_count"] > 0
    assert payload["line_count"] >= 4
    assert "storage_path" not in payload
    assert str(extraction_env["upload_dir"]) not in response.text

    with extraction_env["session_factory"]() as db:
        stored = db.get(ResumeVersion, rv_id)
        assert stored is not None
        assert stored.raw_text == payload["raw_text"]


def test_docx_text_extraction_preserves_headers_bullets_and_tables(extraction_env):
    docx_bytes = _build_docx(
        paragraphs=["SUMMARY", "Systems Engineer with 6 years experience"],
        header="Grace Hopper | 2020 - 2026",
        bullet_items=["Built reliable parsers", "Maintained SQLAlchemy models"],
        table_rows=[["Skill", "Level"], ["Python", "Expert"]],
    )
    rv_id, _ = _seed_stored_resume(
        extraction_env,
        filename=f"{uuid.uuid4().hex}.docx",
        content=docx_bytes,
        mime_type=DOCX_MIME,
        original_filename="grace.docx",
    )

    response = extraction_env["client"].post(f"/api/resumes/{rv_id}/extract")
    assert response.status_code == 200
    text = response.json()["raw_text"]

    assert "Grace Hopper | 2020 - 2026" in text
    assert "SUMMARY" in text
    assert "- Built reliable parsers" in text
    assert "- Maintained SQLAlchemy models" in text
    assert "Python | Expert" in text

    with extraction_env["session_factory"]() as db:
        assert db.get(ResumeVersion, rv_id).raw_text == text


def test_empty_pdf_and_docx_rejected(tmp_path: Path):
    empty_pdf = tmp_path / "empty.pdf"
    doc = pymupdf.open()
    doc.new_page()
    empty_pdf.write_bytes(doc.tobytes())
    doc.close()

    with pytest.raises(DocumentEmptyError):
        extract_text_from_file(empty_pdf, mime_type=PDF_MIME)

    empty_docx = tmp_path / "empty.docx"
    empty_docx.write_bytes(_build_docx(paragraphs=["   ", ""]))

    with pytest.raises(DocumentEmptyError):
        extract_text_from_file(empty_docx, mime_type=DOCX_MIME)


def test_corrupted_pdf_and_docx_rejected(extraction_env):
    bad_pdf_id, _ = _seed_stored_resume(
        extraction_env,
        filename=f"{uuid.uuid4().hex}.pdf",
        content=b"%PDF-1.4 corrupted garbage bytes",
        mime_type=PDF_MIME,
    )
    r_pdf = extraction_env["client"].post(f"/api/resumes/{bad_pdf_id}/extract")
    assert r_pdf.status_code == 422
    assert str(extraction_env["upload_dir"]) not in r_pdf.text

    bad_docx_id, _ = _seed_stored_resume(
        extraction_env,
        filename=f"{uuid.uuid4().hex}.docx",
        content=b"PK\x03\x04 not a valid zip archive",
        mime_type=DOCX_MIME,
        version_number=2,
    )
    r_docx = extraction_env["client"].post(f"/api/resumes/{bad_docx_id}/extract")
    assert r_docx.status_code == 422


def test_unsupported_file_type_rejected(tmp_path: Path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("plain text", encoding="utf-8")

    with pytest.raises(UnsupportedDocumentError):
        extract_text_from_file(txt_file)

    pdf_file = tmp_path / "file.pdf"
    pdf_file.write_bytes(_build_pdf(["Hello"]))
    with pytest.raises(UnsupportedDocumentError):
        extract_text_from_file(pdf_file, mime_type="text/plain")


def test_missing_resume_record_returns_404(extraction_env):
    response = extraction_env["client"].post(f"/api/resumes/{uuid.uuid4()}/extract")
    assert response.status_code == 404


def test_missing_stored_file_returns_404_without_path_leak(extraction_env):
    rv_id, file_path = _seed_stored_resume(
        extraction_env,
        filename=f"{uuid.uuid4().hex}.pdf",
        content=_build_pdf(["Will be deleted"]),
        mime_type=PDF_MIME,
    )
    file_path.unlink()

    response = extraction_env["client"].post(f"/api/resumes/{rv_id}/extract")
    assert response.status_code == 404
    assert str(extraction_env["upload_dir"]) not in response.text


def test_path_traversal_blocked_on_stored_path(tmp_path: Path):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    outside_file = tmp_path / "secret.pdf"
    outside_file.write_bytes(_build_pdf(["Top Secret"]))

    with pytest.raises(InvalidStoragePathError):
        resolve_stored_resume_path(str(upload_dir), "../secret.pdf")

    with pytest.raises(InvalidStoragePathError):
        resolve_stored_resume_path(str(upload_dir), str(outside_file))

    with pytest.raises(StoredFileMissingError):
        resolve_stored_resume_path(str(upload_dir), "missing_dir/missing.pdf")


def test_historical_resume_versions_preserved(extraction_env):
    v1_bytes = _build_pdf(["Version 1 Content", "2020 - 2022"])
    v2_bytes = _build_docx(["Version 2 Content", "2022 - 2026"])

    v1_id, v1_path = _seed_stored_resume(
        extraction_env,
        filename=f"{uuid.uuid4().hex}.pdf",
        content=v1_bytes,
        mime_type=PDF_MIME,
        version_number=1,
        original_filename="v1.pdf",
        raw_text="Previously extracted v1 text",
        is_active=False,
    )
    v2_id, v2_path = _seed_stored_resume(
        extraction_env,
        filename=f"{uuid.uuid4().hex}.docx",
        content=v2_bytes,
        mime_type=DOCX_MIME,
        version_number=2,
        original_filename="v2.docx",
        raw_text="",
        is_active=True,
    )

    response = extraction_env["client"].post(f"/api/resumes/{v2_id}/extract")
    assert response.status_code == 200
    assert "Version 2 Content" in response.json()["raw_text"]

    # Confirm v1 DB record and both stored files are completely preserved.
    assert v1_path.read_bytes() == v1_bytes
    assert v2_path.read_bytes() == v2_bytes

    with extraction_env["session_factory"]() as db:
        v1 = db.get(ResumeVersion, v1_id)
        v2 = db.get(ResumeVersion, v2_id)
        assert v1 is not None and v2 is not None
        assert v1.raw_text == "Previously extracted v1 text"
        assert v1.is_active is False
        assert "Version 2 Content" in v2.raw_text
        assert v2.is_active is True
