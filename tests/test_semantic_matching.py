from __future__ import annotations

import math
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
from app.models import EmploymentType, MatchCategory, WorkMode
from app.services.job_matching.engine import (
    CandidateMatchInput,
    JobMatchInput,
)
from app.services.semantic_matching.embedding_service import EmbeddingService
from app.services.semantic_matching.evaluation import (
    evaluate_dataset,
    keyword_jaccard_similarity,
    spearman_correlation,
)
from app.services.semantic_matching.evaluation_dataset import EVALUATION_DATASET
from app.services.semantic_matching.hybrid import (
    evaluate_hybrid_match,
    evaluate_semantic_similarity,
)
from app.services.semantic_matching.model_manager import (
    SemanticDependencyMissingError,
    SemanticModelLoadError,
    SemanticModelManager,
    SemanticModelNotInstalledError,
)
from app.services.semantic_matching.semantic_config import SemanticConfig
from app.services.semantic_matching.similarity import (
    classify_similarity,
    cosine_similarity,
    normalize_vector,
    prepare_text,
    shorten_excerpt,
)
from tests.auth_helpers import create_user_and_headers, make_test_settings


class _DeterministicMockBackend:
    """Fast local mock embedding backend mapping concepts to orthogonal axes."""

    model_name = "mock/concept-embed-v1"
    device = "cpu"

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_with = fail_with

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        axes = [
            ("backend", "server-side", "rest", "http", "api", "django", "fastapi", "endpoint", "microservice"),
            ("database", "postgres", "postgresql", "relational", "sql", "rdbms", "schema", "orm"),
            ("mobile", "flutter", "dart", "cross-platform", "ios", "android", "react native"),
            ("security", "auth", "jwt", "argon2", "oauth", "rbac", "credential"),
            ("dental", "radiography", "patient", "nurse", "hygienist"),
            ("warehouse", "forklift", "freight", "pallet", "logistics"),
            ("wood", "furniture", "dining table", "workshop"),
            ("embedded", "firmware", "robotics", "iot"),
        ]
        vec = [float(sum(1 for kw in group if kw in low)) for group in axes]
        if all(v == 0.0 for v in vec):
            # Neutral distinct direction based on length parity
            return [0.0] * len(axes) + [1.0, 0.0]
        return vec + [0.0, 0.0]

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        normalize_embeddings: bool = True,
    ) -> list[list[float]]:
        if self.fail_with is not None:
            raise self.fail_with
        self.calls.append(list(texts))
        out = []
        for t in texts:
            v = self._vec(t)
            out.append(normalize_vector(v) if normalize_embeddings else v)
        return out


# ---------------------------------------------------------------------------
# Text prep, normalization, and cosine similarity
# ---------------------------------------------------------------------------


def test_prepare_text_handles_empty_malformed_and_max_length():
    assert prepare_text(None) == ""
    assert prepare_text(12345) == ""  # type: ignore[arg-type]
    assert prepare_text(["not", "a", "string"]) == ""  # type: ignore[arg-type]
    assert prepare_text("   \n\t\x00  ") == ""
    assert prepare_text("Hello\u00a0\u00a0world\n\n  test") == "Hello world test"

    long_text = " ".join(["python"] * 500)
    truncated = prepare_text(long_text, max_chars=50)
    assert len(truncated) <= 50
    assert truncated.endswith("python")

    excerpt = shorten_excerpt(long_text, max_chars=40)
    assert excerpt is not None
    assert len(excerpt) <= 41  # max_chars + ellipsis
    assert excerpt.endswith("…")
    assert shorten_excerpt("") is None


def test_normalize_vector_and_cosine_similarity():
    vec = normalize_vector([3.0, 4.0])
    assert math.isclose(vec[0], 0.6, rel_tol=1e-6)
    assert math.isclose(vec[1], 0.8, rel_tol=1e-6)
    assert math.isclose(sum(v * v for v in vec), 1.0, rel_tol=1e-6)

    # Zero, empty, NaN, Inf, non-numeric handled safely
    assert normalize_vector([]) == []
    assert normalize_vector([0.0, 0.0]) == []
    assert normalize_vector([float("nan"), 1.0]) == []
    assert normalize_vector([float("inf"), 1.0]) == []
    assert normalize_vector(["bad", 1.0]) == []  # type: ignore[list-item]

    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == -1.0
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0]) is None
    assert cosine_similarity([], [1.0]) is None


def test_classify_similarity_thresholds():
    cfg = SemanticConfig(strong_threshold=0.78, moderate_threshold=0.65, weak_threshold=0.50)
    assert classify_similarity(None, cfg) == "insufficient_evidence"
    assert classify_similarity(0.85, cfg) == "strong"
    assert classify_similarity(0.70, cfg) == "moderate"
    assert classify_similarity(0.55, cfg) == "weak"
    assert classify_similarity(0.20, cfg) == "unrelated"


# ---------------------------------------------------------------------------
# Lazy loading, caching, batching, and error handling
# ---------------------------------------------------------------------------


def test_lazy_loading_batching_and_in_process_cache():
    cfg = SemanticConfig(enabled=True, max_cache_entries=4)
    manager = SemanticModelManager(config=cfg)
    assert not manager.is_loaded

    mock_backend = _DeterministicMockBackend()
    manager.set_backend_for_testing(mock_backend)
    assert manager.is_loaded

    svc = EmbeddingService(manager=manager, config=cfg)
    # First batch includes duplicate text and empty/malformed values
    vecs = svc.embed_texts(
        [
            "Built REST APIs using Django and PostgreSQL.",
            "",
            None,
            "Built REST APIs using Django and PostgreSQL.",
            "Flutter mobile app developer.",
        ]
    )
    assert len(vecs) == 5
    assert vecs[1] == []
    assert vecs[2] == []
    assert vecs[0] == vecs[3]
    # Only 2 unique valid strings were sent to the backend in a single batch!
    assert len(mock_backend.calls) == 1
    assert len(mock_backend.calls[0]) == 2
    assert svc.cache_misses == 2
    assert svc.cache_hits == 1

    # Second call with cached strings must not call the backend at all
    vecs_again = svc.embed_texts(["Built REST APIs using Django and PostgreSQL."])
    assert vecs_again[0] == vecs[0]
    assert len(mock_backend.calls) == 1
    assert svc.cache_hits == 2

    # Cache stays bounded to max_cache_entries
    svc.embed_texts([f"unique text number {i}" for i in range(10)])
    assert len(svc._cache) == 4


def test_semantic_disabled_and_missing_model_never_fake_success():
    cand = CandidateMatchInput(skills=["Python", "Django"], headline="Backend Developer")
    job = JobMatchInput(title="Server-Side Engineer", company_name="Acme", description="Build HTTP APIs.")

    # Disabled
    res_disabled = evaluate_hybrid_match(
        cand,
        job,
        semantic_config=SemanticConfig(enabled=False),
    )
    assert res_disabled.semantic_assessment.status == "disabled"
    assert res_disabled.semantic_assessment.overall_similarity is None
    assert res_disabled.semantic_weight_applied == 0.0
    assert res_disabled.hybrid_score == res_disabled.deterministic_result.overall_score

    # Missing model error -> explicit status="model_not_installed"
    mock_missing = _DeterministicMockBackend(
        fail_with=SemanticModelNotInstalledError("not cached")
    )
    res_missing = evaluate_hybrid_match(
        cand,
        job,
        semantic_config=SemanticConfig(enabled=True),
        backend=mock_missing,
    )
    assert res_missing.semantic_assessment.status == "model_not_installed"
    assert res_missing.semantic_assessment.overall_similarity is None
    assert res_missing.semantic_weight_applied == 0.0
    assert res_missing.hybrid_score == res_missing.deterministic_result.overall_score

    # Generic load error -> explicit status="error"
    mock_err = _DeterministicMockBackend(fail_with=SemanticModelLoadError("corrupted"))
    res_err = evaluate_semantic_similarity(
        cand,
        job,
        config=SemanticConfig(enabled=True),
        backend=mock_err,
    )
    assert res_err.status == "error"
    assert res_err.error_detail is not None

    # Dependency missing error -> explicit status="model_not_installed"
    mock_dep = _DeterministicMockBackend(
        fail_with=SemanticDependencyMissingError("install requirements-semantic.txt")
    )
    res_dep = evaluate_semantic_similarity(
        cand,
        job,
        config=SemanticConfig(enabled=True),
        backend=mock_dep,
    )
    assert res_dep.status == "model_not_installed"


# ---------------------------------------------------------------------------
# Conceptual relationships & hybrid hard-constraint protection
# ---------------------------------------------------------------------------


def test_semantic_recognizes_different_wording_and_rejects_unrelated():
    backend = _DeterministicMockBackend()
    svc = EmbeddingService(config=SemanticConfig(enabled=True))

    sim_strong = svc.similarity(
        "Built REST APIs using Django and PostgreSQL.",
        "Developing backend services, HTTP interfaces, and relational database systems.",
        backend=backend,
    )
    sim_unrelated = svc.similarity(
        "Built REST APIs using Django and PostgreSQL.",
        "Certified dental hygienist with experience in patient radiography.",
        backend=backend,
    )
    sim_weak_kw = svc.similarity(
        "Python scripts to clean marketing CSV spreadsheets.",
        "Embedded Python and C++ firmware drivers for IoT robotics.",
        backend=backend,
    )
    assert sim_strong is not None and sim_strong >= 0.70
    assert sim_unrelated == 0.0
    assert sim_weak_kw is not None and sim_weak_kw < sim_strong


def test_hybrid_never_overrides_hard_constraints_and_redacts_excerpts():
    backend = _DeterministicMockBackend()
    cfg = SemanticConfig(enabled=True, hybrid_semantic_weight=0.25)

    cand = CandidateMatchInput(
        skills=["Django", "PostgreSQL", "REST API"],
        headline="Python Backend Developer",
        location="Bengaluru, India",
        preferred_work_modes=[WorkMode.REMOTE],
        preferred_employment_types=[EmploymentType.FULL_TIME],
    )
    # Strong semantic match, BUT hard mismatch on work mode (onsite in Berlin) & employment type (contract)
    job_conflict = JobMatchInput(
        title="Server-Side HTTP API Engineer",
        company_name="Acme",
        description="A" * 500 + " backend services and relational database systems",
        work_mode=WorkMode.ONSITE,
        location="Berlin, Germany",
        employment_type=EmploymentType.CONTRACT,
    )
    res = evaluate_hybrid_match(cand, job_conflict, semantic_config=cfg, backend=backend)
    assert res.semantic_assessment.status == "available"
    assert res.semantic_assessment.deterministic_alignment == "conflicts"
    assert res.semantic_weight_applied == 0.0
    assert res.hybrid_score == res.deterministic_result.overall_score
    # Ensure excerpts are strictly bounded (never full resume/JD dump)
    for ev in res.semantic_assessment.evidence:
        if ev.job_excerpt:
            assert len(ev.job_excerpt) <= 165

    # Compatible job blends deterministic & semantic scores transparently
    job_ok = JobMatchInput(
        title="Server-Side HTTP API Engineer",
        company_name="Acme",
        description="Develop backend services and relational database systems.",
        required_skills=["Django", "PostgreSQL"],
        work_mode=WorkMode.REMOTE,
        location="India, Anywhere",
        employment_type=EmploymentType.FULL_TIME,
    )
    res_ok = evaluate_hybrid_match(cand, job_ok, semantic_config=cfg, backend=backend)
    assert res_ok.semantic_assessment.status == "available"
    assert res_ok.semantic_weight_applied == 0.25
    assert res_ok.hybrid_score is not None
    assert res_ok.hybrid_category in {MatchCategory.STRONG_MATCH, MatchCategory.GOOD_MATCH}


# ---------------------------------------------------------------------------
# Evaluation dataset structure & metrics harness
# ---------------------------------------------------------------------------


def test_evaluation_dataset_structure_and_metrics_with_mock():
    assert len(EVALUATION_DATASET) >= 40
    cats = {p.category for p in EVALUATION_DATASET}
    labels = {p.expected_label for p in EVALUATION_DATASET}
    assert {"skills", "experience", "projects", "title"}.issubset(cats)
    assert {"strong", "moderate", "weak", "unrelated", "insufficient_evidence"}.issubset(labels)
    assert len({p.pair_id for p in EVALUATION_DATASET}) == len(EVALUATION_DATASET)

    assert keyword_jaccard_similarity("", "hello") is None
    assert spearman_correlation([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == 1.0
    assert spearman_correlation([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]) == -1.0

    svc = EmbeddingService(config=SemanticConfig(enabled=True))
    report = evaluate_dataset(svc, backend=_DeterministicMockBackend())
    assert report.total_pairs == len(EVALUATION_DATASET)
    assert report.insufficient_pairs == 4
    assert report.scored_pairs > 0
    assert report.semantic_spearman is not None


# ---------------------------------------------------------------------------
# API semantic-status endpoint & auth check
# ---------------------------------------------------------------------------


def test_semantic_status_endpoint_requires_auth_and_reports_disabled():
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
    sf = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    settings = make_test_settings(environment="test")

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
            _, headers = create_user_and_headers(db, settings, email="sem-status@example.com")
            db.commit()

        with TestClient(app) as client:
            assert client.get("/api/jobs/matches/semantic-status").status_code == 401
            resp = client.get("/api/jobs/matches/semantic-status", headers=headers)
            assert resp.status_code == 200
            body = resp.json()
            assert body["enabled"] is False
            assert body["status"] == "disabled"
            assert body["local_files_only"] is True
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


# ---------------------------------------------------------------------------
# Optional live-model smoke test (runs ONLY when local model cache exists)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not Path(".model_cache").exists(),
    reason="Local semantic model cache not present; run scripts/download_semantic_model.py to enable.",
)
def test_live_local_model_smoke_if_installed():
    cfg = SemanticConfig(
        enabled=True,
        cache_dir=".model_cache",
        local_files_only=True,
    )
    svc = EmbeddingService(config=cfg)
    try:
        s_high = svc.similarity(
            "Built REST APIs using Django and PostgreSQL.",
            "Experience developing backend services, HTTP interfaces, and relational database systems.",
        )
        s_low = svc.similarity(
            "Built REST APIs using Django and PostgreSQL.",
            "Certified dental hygienist with experience in patient scheduling and radiography.",
        )
    except (SemanticDependencyMissingError, SemanticModelNotInstalledError):
        pytest.skip("Optional semantic model or sentence-transformers not installed.")

    assert s_high is not None and s_low is not None
    assert s_high > s_low
