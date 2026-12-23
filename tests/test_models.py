import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

from app.db.base import Base
from app.models import (
    ApplicationAnswer,
    ApprovalStatus,
    Candidate,
    CandidateMemory,
    MemorySource,
    ResumeVersion,
)


@pytest.fixture()
def db_session():
    """Provide an isolated in-memory SQLite session with FK enforcement enabled."""
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)

    with Session(engine) as session:
        yield session

    engine.dispose()


def _create_candidate(session: Session, email: str = "ada@example.com") -> Candidate:
    candidate = Candidate(
        full_name="Ada Lovelace",
        email=email,
        location="London, UK",
        headline="Backend & Systems Engineer",
    )
    session.add(candidate)
    session.flush()
    return candidate


def test_models_registered_on_metadata():
    expected_tables = {
        "users",
        "candidates",
        "resume_versions",
        "candidate_memories",
        "application_answers",
        "jobs",
        "discovery_runs",
        "candidate_job_matches",
        "candidate_discovery_tasks",
        "discovered_companies",
    }
    assert expected_tables.issubset(Base.metadata.tables.keys())


def test_postgresql_ddl_compilation():
    pg_dialect = postgresql.dialect()
    ddl_by_table = {
        name: str(CreateTable(table).compile(dialect=pg_dialect))
        for name, table in Base.metadata.tables.items()
    }

    assert "UUID" in ddl_by_table["candidates"]
    assert "TIMESTAMP WITH TIME ZONE" in ddl_by_table["candidates"]
    assert "JSONB" in ddl_by_table["resume_versions"]
    assert "ck_resume_versions_version_number_positive" in ddl_by_table["resume_versions"]
    assert "ck_candidate_memories_confidence_range" in ddl_by_table["candidate_memories"]
    assert "ck_candidate_memories_approval_status" in ddl_by_table["candidate_memories"]
    assert "ck_candidate_memories_memory_source" in ddl_by_table["candidate_memories"]
    assert "ck_application_answers_approval_status" in ddl_by_table["application_answers"]


def test_candidate_multiple_resume_versions_preserve_history(db_session: Session):
    candidate = _create_candidate(db_session)

    v1 = ResumeVersion(
        candidate_id=candidate.id,
        version_number=1,
        label="Initial Draft",
        original_filename="ada_v1.pdf",
        mime_type="application/pdf",
        file_hash="a" * 64,
        raw_text="Experience v1",
        structured_data={"skills": ["Python"]},
        is_active=False,
    )
    v2 = ResumeVersion(
        candidate_id=candidate.id,
        version_number=2,
        label="Backend Focus",
        original_filename="ada_v2.docx",
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        file_hash="b" * 64,
        raw_text="Experience v2",
        structured_data={"skills": ["Python", "PostgreSQL"]},
        is_active=True,
    )
    db_session.add_all([v1, v2])
    db_session.commit()
    db_session.refresh(candidate)

    assert candidate.created_at is not None
    assert candidate.updated_at is not None
    assert [rv.version_number for rv in candidate.resume_versions] == [2, 1]
    assert candidate.resume_versions[0].structured_data == {
        "skills": ["Python", "PostgreSQL"]
    }
    assert candidate.resume_versions[1].raw_text == "Experience v1"


def test_duplicate_candidate_email_rejected(db_session: Session):
    _create_candidate(db_session, email="dup@example.com")
    db_session.commit()

    with pytest.raises(IntegrityError):
        _create_candidate(db_session, email="dup@example.com")
    db_session.rollback()


def test_resume_version_constraints(db_session: Session):
    candidate = _create_candidate(db_session)

    db_session.add(
        ResumeVersion(
            candidate_id=candidate.id,
            version_number=1,
            original_filename="r1.pdf",
            mime_type="application/pdf",
            file_hash="c" * 64,
            raw_text="text",
        )
    )
    db_session.commit()

    # Duplicate version_number for same candidate
    db_session.add(
        ResumeVersion(
            candidate_id=candidate.id,
            version_number=1,
            original_filename="r1_dup.pdf",
            mime_type="application/pdf",
            file_hash="d" * 64,
            raw_text="text",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Non-positive version_number
    db_session.add(
        ResumeVersion(
            candidate_id=candidate.id,
            version_number=0,
            original_filename="r0.pdf",
            mime_type="application/pdf",
            file_hash="e" * 64,
            raw_text="text",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_candidate_memories_provenance_and_set_null(db_session: Session):
    candidate = _create_candidate(db_session)
    resume = ResumeVersion(
        candidate_id=candidate.id,
        version_number=1,
        original_filename="ada.pdf",
        mime_type="application/pdf",
        file_hash="f" * 64,
        raw_text="5 years of Python",
    )
    db_session.add(resume)
    db_session.flush()

    m1 = CandidateMemory(
        candidate_id=candidate.id,
        resume_version_id=resume.id,
        category="skill",
        memory_key="python_experience",
        value="5 years of Python backend development",
        source_type=MemorySource.RESUME,
        source_reference="Experience section, page 1",
        confidence=0.92,
    )
    m2 = CandidateMemory(
        candidate_id=candidate.id,
        category="preference",
        memory_key="work_mode",
        value="Remote or hybrid",
        source_type=MemorySource.USER_INPUT,
        confidence=1.0,
        approval_status=ApprovalStatus.APPROVED,
    )
    db_session.add_all([m1, m2])
    db_session.commit()

    assert m1.approval_status is ApprovalStatus.PENDING
    assert m2.approval_status is ApprovalStatus.APPROVED
    assert len(candidate.memories) == 2

    # Deleting a resume version must keep the memory with resume_version_id set to NULL.
    db_session.delete(resume)
    db_session.commit()
    db_session.expire_all()

    refreshed = db_session.get(CandidateMemory, m1.id)
    assert refreshed is not None
    assert refreshed.resume_version_id is None


def test_memory_confidence_check_constraint(db_session: Session):
    candidate = _create_candidate(db_session)

    db_session.add(
        CandidateMemory(
            candidate_id=candidate.id,
            category="skill",
            memory_key="invalid",
            value="Out of bounds confidence",
            source_type=MemorySource.INFERRED,
            confidence=1.5,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_application_answers_and_candidate_cascade_delete(db_session: Session):
    candidate = _create_candidate(db_session)
    resume = ResumeVersion(
        candidate_id=candidate.id,
        version_number=1,
        original_filename="cv.pdf",
        mime_type="application/pdf",
        file_hash="1" * 64,
        raw_text="Resume text",
    )
    memory = CandidateMemory(
        candidate_id=candidate.id,
        category="constraint",
        memory_key="notice_period",
        value="30 days",
        source_type=MemorySource.USER_INPUT,
    )
    answer_1 = ApplicationAnswer(
        candidate_id=candidate.id,
        question="What is your notice period?",
        answer="I can join within 30 days.",
        category="availability",
        approval_status=ApprovalStatus.APPROVED,
    )
    answer_2 = ApplicationAnswer(
        candidate_id=candidate.id,
        question="Are you authorized to work remotely?",
        answer="Yes.",
        category="work_authorization",
    )
    db_session.add_all([resume, memory, answer_1, answer_2])
    db_session.commit()

    assert len(candidate.application_answers) == 2
    assert answer_2.approval_status is ApprovalStatus.PENDING

    db_session.delete(candidate)
    db_session.commit()

    assert db_session.scalars(select(ResumeVersion)).all() == []
    assert db_session.scalars(select(CandidateMemory)).all() == []
    assert db_session.scalars(select(ApplicationAnswer)).all() == []
