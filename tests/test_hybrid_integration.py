from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal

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
    Candidate,
    CandidateJobMatch,
    CandidateMemory,
    EmploymentType,
    Job,
    JobStatus,
    MatchCategory,
    MemorySource,
    ResumeVersion,
    WorkMode,
)
from app.services.job_matching.service import (
    build_candidate_match_input,
    get_or_compute_job_match,
    run_matching_for_candidate,
)
from app.services.semantic_matching.embedding_service import EmbeddingService
from app.services.semantic_matching.evaluation_compare import run_three_way_evaluation
from app.services.semantic_matching.evaluation_dataset import EVALUATION_DATASET
from app.services.semantic_matching.evaluation_holdout import HOLDOUT_EVALUATION_DATASET
from app.services.semantic_matching.model_manager import (
    SemanticModelLoadError,
    SemanticModelNotInstalledError,
)
from app.services.semantic_matching.runtime import (
    get_semantic_runtime,
    reset_semantic_runtime_for_testing,
)
from app.services.semantic_matching.semantic_config import SemanticConfig
from app.services.semantic_matching.similarity import normalize_vector
from tests.auth_helpers import create_user_and_headers, make_test_settings


class _ConceptMockBackend:
    model_name = "mock/bge-small-test"
    device = "cpu"

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.encode_calls = 0

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        normalize_embeddings: bool = True,
    ) -> list[list[float]]:
        if self.fail_with is not None:
            raise self.fail_with
        self.encode_calls += 1
        axes = (
            ("python", "django", "fastapi", "backend", "server-side", "rest", "http", "api", "service"),
            ("postgres", "postgresql", "relational", "database", "sql", "schema", "alembic"),
            ("flutter", "dart", "mobile", "ios", "android", "cross-platform"),
            ("dental", "patient", "radiography", "chef", "pastry", "tax"),
        )
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            raw = [float(sum(1 for kw in grp if kw in low)) for grp in axes]
            if all(v == 0.0 for v in raw):
                raw = [0.0, 0.0, 0.0, 0.0, 1.0]
            else:
                raw.append(0.0)
            out.append(normalize_vector(raw) if normalize_embeddings else raw)
        return out


@pytest.fixture()
def hybrid_env():
    reset_semantic_runtime_for_testing()
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_fks(dbapi_connection, _connection_record):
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
        environment="test",
        semantic_matching_enabled=True,
        semantic_model_name="mock/bge-small-test",
        semantic_hybrid_weight=0.25,
    )

    def _override_db():
        db = sf()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: settings

    with sf() as db:
        user_a, headers_a = create_user_and_headers(db, settings, email="hyb-a@example.com")
        user_b, headers_b = create_user_and_headers(db, settings, email="hyb-b@example.com")
        cand_a = Candidate(
            user_id=user_a.id,
            full_name="Alice Hybrid",
            email="hyb-a@example.com",
            location="Bengaluru, India",
            headline="Python Backend Developer",
        )
        cand_b = Candidate(
            user_id=user_b.id,
            full_name="Bob Hybrid",
            email="hyb-b@example.com",
            location="Berlin, Germany",
            headline="Designer",
        )
        db.add_all([cand_a, cand_b])
        db.flush()

        db.add(
            ResumeVersion(
                candidate_id=cand_a.id,
                version_number=1,
                original_filename="alice.pdf",
                mime_type="application/pdf",
                storage_path="secret/alice.pdf",
                file_hash="b" * 64,
                raw_text="",
                is_active=True,
                structured_data={
                    "skills": ["Django", "PostgreSQL", "REST API"],
                    "headline": {
                        "value": "Python Backend Developer",
                        "certainty": "high",
                        "source_section": "header",
                        "source_text": "Python Backend Developer",
                    },
                    "projects": [
                        {
                            "name": "Job Ingestion Pipeline",
                            "technologies": ["FastAPI", "PostgreSQL"],
                            "highlights": ["Built async HTTP services and relational schema migrations."],
                            "source_section": "projects",
                            "source_text": "Built async HTTP services and relational schema migrations.",
                        }
                    ],
                },
            )
        )
        db.add(
            CandidateMemory(
                candidate_id=cand_a.id,
                category="career_preferences",
                memory_key="preferred_work_modes",
                value="remote",
                source_type=MemorySource.USER_INPUT,
                confidence=1.0,
                approval_status=ApprovalStatus.APPROVED,
            )
        )
        db.add(
            CandidateMemory(
                candidate_id=cand_a.id,
                category="projects",
                memory_key="approved_proj",
                value="Automated document extraction and relational database service",
                source_type=MemorySource.USER_INPUT,
                confidence=1.0,
                approval_status=ApprovalStatus.APPROVED,
            )
        )
        db.add(
            CandidateMemory(
                candidate_id=cand_a.id,
                category="projects",
                memory_key="pending_proj",
                value="UNAPPROVED secret project text",
                source_type=MemorySource.RESUME,
                confidence=0.5,
                approval_status=ApprovalStatus.PENDING,
            )
        )
        now = datetime.now(timezone.utc)
        job_match = Job(
            title="Server-Side HTTP API Engineer",
            company_name="CloudCo",
            location="India, Anywhere",
            work_mode=WorkMode.REMOTE,
            employment_type=EmploymentType.FULL_TIME,
            required_skills=["Django", "PostgreSQL"],
            description="Develop backend services, HTTP interfaces, and relational database systems.",
            source_name="jobicy",
            external_job_id="hyb-1",
            original_url="https://jobicy.com/jobs/hyb-1",
            canonical_url="https://jobicy.com/jobs/hyb-1",
            first_discovered_at=now,
            last_seen_at=now,
            status=JobStatus.ACTIVE,
        )
        job_hard_conflict = Job(
            title="Backend API & Relational DB Engineer",
            company_name="OnsiteOnlyCorp",
            location="Tokyo, Japan",
            work_mode=WorkMode.ONSITE,
            employment_type=EmploymentType.FULL_TIME,
            required_skills=["Django", "PostgreSQL"],
            description="Build backend services and relational database systems.",
            source_name="jobicy",
            external_job_id="hyb-2",
            original_url="https://jobicy.com/jobs/hyb-2",
            canonical_url="https://jobicy.com/jobs/hyb-2",
            first_discovered_at=now,
            last_seen_at=now,
            status=JobStatus.ACTIVE,
        )
        db.add_all([job_match, job_hard_conflict])
        db.commit()

    with TestClient(app) as client:
        yield {
            "client": client,
            "sf": sf,
            "settings": settings,
            "cand_a": cand_a,
            "headers_a": headers_a,
            "headers_b": headers_b,
            "job_match": job_match,
            "job_conflict": job_hard_conflict,
        }

    app.dependency_overrides.clear()
    reset_semantic_runtime_for_testing()
    engine.dispose()


def test_end_to_end_hybrid_workflow_provenance_and_hard_constraint(hybrid_env):
    client = hybrid_env["client"]
    settings = hybrid_env["settings"]
    headers_a = hybrid_env["headers_a"]
    headers_b = hybrid_env["headers_b"]
    job_match = hybrid_env["job_match"]
    job_conflict = hybrid_env["job_conflict"]
    sf = hybrid_env["sf"]

    # Inject mock backend into the process-wide runtime singleton
    sem_cfg = SemanticConfig.from_settings(settings)
    manager, service = get_semantic_runtime(sem_cfg)
    mock_backend = _ConceptMockBackend()
    manager.set_backend_for_testing(mock_backend)

    # Confirm approved project memory is included & pending project memory is excluded
    with sf() as db:
        cand = db.get(Candidate, hybrid_env["cand_a"].id)
        db.refresh(cand, attribute_names=["resume_versions", "memories"])
        cand_in = build_candidate_match_input(cand)
        joined_projects = " ".join(cand_in.projects)
        assert "Job Ingestion Pipeline" in joined_projects
        assert "Automated document extraction" in joined_projects
        assert "UNAPPROVED secret project text" not in joined_projects

    # Semantic status endpoint reuses the loaded singleton
    st = client.get("/api/jobs/matches/semantic-status", headers=headers_a)
    assert st.status_code == 200
    assert st.json()["status"] == "available"
    assert st.json()["loaded"] is True

    # Run hybrid matching via the REAL existing endpoint
    run_resp = client.post(
        "/api/jobs/matches/run",
        json={"max_jobs": 10, "use_semantic": True},
        headers=headers_a,
    )
    assert run_resp.status_code == 200
    run_body = run_resp.json()
    assert run_body["scoring_method"] == "hybrid"
    assert run_body["semantic_status"] == "available"
    assert run_body["semantic_used_count"] == 1
    assert run_body["created_count"] == 2
    # Single batched pre-embed call warmed the LRU cache -> zero per-job encode calls!
    assert mock_backend.encode_calls == 1

    # Verify persisted provenance in DB and API response
    items = client.get("/api/jobs/matches", headers=headers_a).json()
    by_job = {i["job_id"]: i for i in items}

    ok_item = by_job[str(job_match.id)]
    assert ok_item["scoring_method"] == "hybrid"
    assert ok_item["hybrid_version"] == "hybrid_v1"
    assert ok_item["semantic_enabled"] is True
    assert ok_item["semantic_status"] == "available"
    assert ok_item["semantic_model_name"] == "mock/bge-small-test"
    assert ok_item["deterministic_score"] is not None
    assert ok_item["semantic_score"] is not None
    assert ok_item["explanation"]["semantic"]["status"] == "available"
    assert "projects" in ok_item["explanation"]["semantic"]["relationship_scores"]
    assert ok_item["explanation"]["score_change_reason"] is not None
    assert "storage_path" not in ok_item["job"]
    assert "UNAPPROVED secret project text" not in str(ok_item)

    # Hard-constraint mismatch MUST cap semantic override!
    bad_item = by_job[str(job_conflict.id)]
    assert bad_item["scoring_method"] == "deterministic"
    assert bad_item["overall_score"] == bad_item["deterministic_score"]
    assert bad_item["semantic_score"] is not None
    assert bad_item["explanation"]["semantic"]["deterministic_alignment"] == "conflicts"
    assert "hard-constraint" in bad_item["semantic_fallback_reason"].lower()

    # Cross-user ownership strictly enforced
    assert client.get(f"/api/jobs/matches/{ok_item['id']}", headers=headers_b).status_code == 403

    # Repeat run with identical state hits unchanged_count=2 and makes 0 new backend calls
    run_2 = client.post(
        "/api/jobs/matches/run",
        json={"max_jobs": 10, "use_semantic": True},
        headers=headers_a,
    ).json()
    assert run_2["unchanged_count"] == 2
    assert run_2["updated_count"] == 0
    assert mock_backend.encode_calls == 1
    assert service.cache_hits > 0


@pytest.mark.parametrize(
    "exc_cls,expected_status",
    [
        (SemanticModelNotInstalledError, "model_not_installed"),
        (SemanticModelLoadError, "error"),
        (RuntimeError, "error"),
    ],
)
def test_workflow_graceful_semantic_fallback_provenance(hybrid_env, exc_cls, expected_status):
    sf = hybrid_env["sf"]
    cand_a = hybrid_env["cand_a"]
    job_match = hybrid_env["job_match"]

    sem_cfg = SemanticConfig(enabled=True, model_name="mock/fail-model", hybrid_semantic_weight=0.25)
    failing_backend = _ConceptMockBackend(fail_with=exc_cls("simulated failure"))
    svc = EmbeddingService(config=sem_cfg)

    with sf() as db:
        res = run_matching_for_candidate(
            db,
            cand_a.id,
            max_jobs=5,
            semantic_config=sem_cfg,
            embedding_service=svc,
            semantic_backend=failing_backend,
        )
        assert res.scoring_method == "deterministic_fallback"
        assert res.semantic_fallback_count == 2
        assert res.semantic_used_count == 0
        assert res.failed_count == 0

        row = db.scalar(
            select(CandidateJobMatch).where(
                CandidateJobMatch.candidate_id == cand_a.id,
                CandidateJobMatch.job_id == job_match.id,
            )
        )
        assert row is not None
        assert row.scoring_method == "deterministic_fallback"
        assert row.semantic_enabled is True
        assert row.semantic_status == expected_status
        assert row.semantic_score is None
        assert row.overall_score == row.deterministic_score
        assert row.semantic_fallback_reason is not None


def test_historical_deterministic_row_upgrades_when_semantic_enabled(hybrid_env):
    sf = hybrid_env["sf"]
    cand_a = hybrid_env["cand_a"]
    job_match = hybrid_env["job_match"]

    with sf() as db:
        # 1. Compute initial row with semantic disabled
        m_det = get_or_compute_job_match(
            db,
            cand_a.id,
            job_match.id,
            semantic_config=SemanticConfig(enabled=False),
        )
        assert m_det is not None
        assert m_det.scoring_method == "deterministic"
        assert m_det.semantic_enabled is False
        assert m_det.semantic_score is None

        # 2. Request same job with semantic enabled -> upgrades row in place with provenance!
        sem_cfg = SemanticConfig(enabled=True, model_name="mock/upgrade-v1", hybrid_semantic_weight=0.25)
        m_hyb = get_or_compute_job_match(
            db,
            cand_a.id,
            job_match.id,
            semantic_config=sem_cfg,
            embedding_service=EmbeddingService(config=sem_cfg),
            semantic_backend=_ConceptMockBackend(),
        )
        assert m_hyb is not None
        assert m_hyb.id == m_det.id
        assert m_hyb.scoring_method == "hybrid"
        assert m_hyb.semantic_enabled is True
        assert m_hyb.semantic_score is not None
        assert m_hyb.hybrid_version == "hybrid_v1"
        assert m_hyb.overall_score != Decimal("-1.00")
        assert m_hyb.match_category in {
            MatchCategory.STRONG_MATCH,
            MatchCategory.GOOD_MATCH,
            MatchCategory.MODERATE_MATCH,
            MatchCategory.LOW_MATCH,
        }


def test_runtime_singleton_thread_safe_and_holdout_split_disjoint():
    reset_semantic_runtime_for_testing()
    cfg = SemanticConfig(enabled=True, model_name="mock/concurrent")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: get_semantic_runtime(cfg), range(8)))

    first_mgr, first_svc = results[0]
    assert all(m is first_mgr and s is first_svc for m, s in results)
    reset_semantic_runtime_for_testing()

    # Verify zero ID/pair leakage between dev (44) and holdout (36) splits!
    dev_ids = {p.pair_id for p in EVALUATION_DATASET}
    holdout_ids = {p.pair_id for p in HOLDOUT_EVALUATION_DATASET}
    assert dev_ids.isdisjoint(holdout_ids)
    assert len(EVALUATION_DATASET) == 44
    assert len(HOLDOUT_EVALUATION_DATASET) == 36
    assert len(EVALUATION_DATASET) + len(HOLDOUT_EVALUATION_DATASET) == 80

    # Three-way evaluation harness runs cleanly on mock backend
    rep = run_three_way_evaluation(
        "holdout",
        HOLDOUT_EVALUATION_DATASET,
        EmbeddingService(config=cfg),
        config=cfg,
        backend=_ConceptMockBackend(),
    )
    assert rep.scored_pairs > 0
    assert rep.insufficient_pairs == 4
    assert "0.65" in rep.threshold_sensitivity
