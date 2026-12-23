import hashlib
import uuid
from pathlib import Path

import pytest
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
from app.services.resume_comparison import (
    compare_extracted_texts,
    compute_content_hash,
    normalize_text_for_comparison,
)

PDF_MIME = "application/pdf"
DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


@pytest.fixture()
def compare_env(tmp_path: Path):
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
        c1_id, c2_id = c1.id, c2.id

    with TestClient(app, headers=headers) as client:
        yield {
            "client": client,
            "session_factory": session_factory,
            "upload_dir": upload_dir,
            "candidate_1_id": c1_id,
            "candidate_2_id": c2_id,
        }

    app.dependency_overrides.clear()
    engine.dispose()


def _seed_version(
    env: dict,
    *,
    candidate_id: uuid.UUID,
    version_number: int,
    raw_text: str,
    file_hash: str,
    mime_type: str = PDF_MIME,
    is_active: bool = True,
) -> tuple[uuid.UUID, Path]:
    ext = ".pdf" if mime_type == PDF_MIME else ".docx"
    filename = f"{uuid.uuid4().hex}{ext}"
    candidate_dir = env["upload_dir"] / str(candidate_id)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    file_path = candidate_dir / filename
    file_path.write_bytes(f"file-bytes-{file_hash}".encode("utf-8"))

    with env["session_factory"]() as db:
        rv = ResumeVersion(
            candidate_id=candidate_id,
            version_number=version_number,
            original_filename=f"resume_v{version_number}{ext}",
            mime_type=mime_type,
            storage_path=f"{candidate_id}/{filename}",
            file_hash=file_hash,
            raw_text=raw_text,
            structured_data=None,
            is_active=is_active,
        )
        db.add(rv)
        db.commit()
        return rv.id, file_path


def test_identical_extracted_text():
    text = "EXPERIENCE\n- Built FastAPI APIs\n2022 - 2025"
    result = compare_extracted_texts(text, text)

    expected_hash = hashlib.sha256(
        normalize_text_for_comparison(text).encode("utf-8")
    ).hexdigest()
    assert result.classification == "identical_content"
    assert result.base_content_hash == expected_hash
    assert result.target_content_hash == expected_hash
    assert result.added_lines == 0
    assert result.removed_lines == 0
    assert result.changed_line_count == 0
    assert result.similarity_ratio == 1.0


def test_whitespace_only_changes_classified_formatting_only():
    base = "EXPERIENCE\n\nSenior Engineer  2021 - 2024\n- Built APIs"
    target = (
        "  EXPERIENCE   \r\n\r\n\r\n"
        "Senior\t\tEngineer   2021 - 2024  \n"
        "   -   Built   APIs  \n\n"
    )
    result = compare_extracted_texts(base, target)

    assert result.classification == "formatting_only"
    assert result.base_content_hash == result.target_content_hash
    assert result.changed_line_count == 0
    assert result.similarity_ratio == 1.0


def test_bullet_formatting_differences_classified_formatting_only():
    base = (
        "HIGHLIGHTS\n"
        "• Designed SQLAlchemy schemas\n"
        "▪ Improved query latency by 40%\n"
        "-5% error rate reduction"
    )
    target = (
        "HIGHLIGHTS\n"
        "* Designed SQLAlchemy schemas\n"
        "\uf0b7 Improved query latency by 40%\n"
        "-5% error rate reduction"
    )
    assert "-5% error rate reduction" in normalize_text_for_comparison(base)

    result = compare_extracted_texts(base, target)
    assert result.classification == "formatting_only"
    assert result.base_content_hash == result.target_content_hash


def test_unicode_normalization_classified_formatting_only():
    # ligature 'ﬁ', decomposed 'e\u0301', curly quotes, en-dash, NBSP, zero-width space
    base = "Pro\ufb01le \u2013 Re\u0301sume\u0301\u200b\n\u201cBackend\u201d\u00a0Engineer"
    target = 'Profile - R\u00e9sum\u00e9\n"Backend" Engineer'

    result = compare_extracted_texts(base, target)
    assert result.classification == "formatting_only"
    assert result.base_content_hash == compute_content_hash(
        normalize_text_for_comparison(target)
    )


def test_meaningful_content_changes_detected():
    base = (
        "SKILLS\n"
        "- Python\n"
        "- FastAPI\n"
        "EXPERIENCE\n"
        "Backend Engineer (2021 - 2023)"
    )
    target = (
        "SKILLS\n"
        "- Python\n"
        "- FastAPI\n"
        "- PostgreSQL\n"
        "EXPERIENCE\n"
        "Senior Backend Engineer (2021 - 2025)"
    )

    result = compare_extracted_texts(base, target)
    assert result.classification == "content_changed"
    assert result.base_content_hash != result.target_content_hash
    assert result.added_lines == 2
    assert result.removed_lines == 1
    assert result.changed_line_count == 3
    assert result.similarity_ratio is not None
    assert 0.0 < result.similarity_ratio < 1.0


def test_unextracted_versions_are_not_comparable(compare_env):
    c1 = compare_env["candidate_1_id"]
    v1_id, _ = _seed_version(
        compare_env,
        candidate_id=c1,
        version_number=1,
        raw_text="EXPERIENCE\nBackend Engineer",
        file_hash="a" * 64,
        is_active=False,
    )
    v2_id, _ = _seed_version(
        compare_env,
        candidate_id=c1,
        version_number=2,
        raw_text="   \n\t ",
        file_hash="b" * 64,
        is_active=True,
    )

    response = compare_env["client"].get(
        "/api/resumes/compare",
        params={"base_version_id": str(v1_id), "target_version_id": str(v2_id)},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["classification"] == "not_comparable"
    assert payload["base_text_available"] is True
    assert payload["target_text_available"] is False
    assert payload["base_content_hash"] is not None
    assert payload["target_content_hash"] is None
    assert payload["similarity_ratio"] is None
    assert payload["file_hashes_match"] is False


def test_missing_resume_version_returns_404(compare_env):
    c1 = compare_env["candidate_1_id"]
    v1_id, _ = _seed_version(
        compare_env,
        candidate_id=c1,
        version_number=1,
        raw_text="Some text",
        file_hash="1" * 64,
    )

    r1 = compare_env["client"].get(
        "/api/resumes/compare",
        params={"base_version_id": str(uuid.uuid4()), "target_version_id": str(v1_id)},
    )
    assert r1.status_code == 404

    r2 = compare_env["client"].get(
        "/api/resumes/compare",
        params={"base_version_id": str(v1_id), "target_version_id": str(uuid.uuid4())},
    )
    assert r2.status_code == 404


def test_cross_candidate_comparison_rejected(compare_env):
    v1_id, _ = _seed_version(
        compare_env,
        candidate_id=compare_env["candidate_1_id"],
        version_number=1,
        raw_text="Candidate 1 resume",
        file_hash="c" * 64,
    )
    v2_id, _ = _seed_version(
        compare_env,
        candidate_id=compare_env["candidate_2_id"],
        version_number=1,
        raw_text="Candidate 2 resume",
        file_hash="d" * 64,
    )

    response = compare_env["client"].get(
        "/api/resumes/compare",
        params={"base_version_id": str(v1_id), "target_version_id": str(v2_id)},
    )
    assert response.status_code == 403
    assert str(compare_env["candidate_2_id"]) not in response.text


def test_file_comparison_separate_from_text_and_history_unchanged(compare_env):
    c1 = compare_env["candidate_1_id"]
    v1_text = "SUMMARY\n• Python Backend Engineer"
    v2_text = "SUMMARY\n- Python   Backend Engineer\n"

    v1_id, v1_path = _seed_version(
        compare_env,
        candidate_id=c1,
        version_number=1,
        raw_text=v1_text,
        file_hash="e" * 64,
        mime_type=PDF_MIME,
        is_active=False,
    )
    v2_id, v2_path = _seed_version(
        compare_env,
        candidate_id=c1,
        version_number=2,
        raw_text=v2_text,
        file_hash="f" * 64,
        mime_type=DOCX_MIME,
        is_active=True,
    )
    v1_bytes_before = v1_path.read_bytes()
    v2_bytes_before = v2_path.read_bytes()

    response = compare_env["client"].get(
        "/api/resumes/compare",
        params={"base_version_id": str(v1_id), "target_version_id": str(v2_id)},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["candidate_id"] == str(c1)
    assert payload["base_version_number"] == 1
    assert payload["target_version_number"] == 2
    assert payload["file_hashes_match"] is False
    assert payload["classification"] == "formatting_only"
    assert "storage_path" not in payload
    assert "raw_text" not in payload
    assert str(compare_env["upload_dir"]) not in response.text

    # Historical records and files must remain completely untouched.
    assert v1_path.read_bytes() == v1_bytes_before
    assert v2_path.read_bytes() == v2_bytes_before
    with compare_env["session_factory"]() as db:
        v1 = db.get(ResumeVersion, v1_id)
        v2 = db.get(ResumeVersion, v2_id)
        assert v1 is not None and v2 is not None
        assert v1.raw_text == v1_text
        assert v1.is_active is False
        assert v2.raw_text == v2_text
        assert v2.is_active is True
