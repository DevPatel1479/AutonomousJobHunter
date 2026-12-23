from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.models import CandidateJobMatch, Job, MatchCategory
from app.services.job_matching.engine import CandidateMatchInput, JobMatchInput
from app.services.semantic_matching.embedding_service import EmbeddingService
from app.services.semantic_matching.hybrid import (
    HYBRID_VERSION,
    HybridMatchResult,
    build_candidate_sections,
    build_job_sections,
    rescale_similarity_to_100,
)
from app.services.semantic_matching.model_manager import EmbeddingBackend
from app.services.semantic_matching.semantic_config import SemanticConfig


def to_decimal_score(value: float | None) -> Decimal | None:
    if value is None:
        return None
    return Decimal(str(value)).quantize(Decimal("0.01"))


@dataclass(frozen=True)
class PreparedMatchFields:
    overall_score: Decimal | None
    deterministic_score: Decimal | None
    semantic_score: Decimal | None
    match_category: MatchCategory
    completeness_score: Decimal
    dimension_scores: dict[str, Any]
    explanation: dict[str, Any]
    algorithm_version: str
    scoring_method: str
    hybrid_version: str | None
    semantic_enabled: bool
    semantic_status: str | None
    semantic_model_name: str | None
    semantic_model_version: str | None
    semantic_fallback_reason: str | None


def warm_batch_embeddings(
    cand_input: CandidateMatchInput,
    jobs: list[Job],
    build_job_fn,
    *,
    service: EmbeddingService,
    config: SemanticConfig,
    backend: EmbeddingBackend | None = None,
) -> tuple[bool, str | None, str | None]:
    """Pre-embed candidate and job sections in one bounded batch to avoid per-job calls.

    Returns `(ok, failure_status, failure_reason)`. Never raises so callers can fall
    back cleanly to deterministic scoring.
    """
    if not config.enabled or not jobs:
        return (True, None, None)

    texts: list[str] = list(build_candidate_sections(cand_input).values())
    for job in jobs:
        job_in: JobMatchInput = build_job_fn(job)
        texts.extend(build_job_sections(job_in).values())

    try:
        service.embed_texts(texts, backend=backend)
        return (True, None, None)
    except Exception as exc:
        from app.services.semantic_matching.model_manager import (
            SemanticDependencyMissingError,
            SemanticModelNotInstalledError,
        )

        status = (
            "model_not_installed"
            if isinstance(exc, (SemanticDependencyMissingError, SemanticModelNotInstalledError))
            else "error"
        )
        return (False, status, str(exc)[:255] or type(exc).__name__)


def build_match_fields(
    hybrid_res: HybridMatchResult,
    semantic_config: SemanticConfig,
) -> PreparedMatchFields:
    """Convert HybridMatchResult into explicit DB columns with full provenance."""
    det = hybrid_res.deterministic_result
    sem = hybrid_res.semantic_assessment

    if sem.status == "available" and hybrid_res.semantic_weight_applied > 0.0:
        scoring_method = "hybrid"
        fallback_reason = None
    elif sem.status == "available":
        # Available, but capped by hard-constraint mismatch or insufficient deterministic data
        scoring_method = "deterministic"
        fallback_reason = (sem.score_change_reason or "")[:255] or None
    elif semantic_config.enabled:
        scoring_method = "deterministic_fallback"
        fallback_reason = (sem.error_detail or f"semantic_status={sem.status}")[:255]
    else:
        scoring_method = "deterministic"
        fallback_reason = None

    sem_score_100 = (
        rescale_similarity_to_100(sem.overall_similarity, semantic_config)
        if sem.status == "available" and sem.overall_similarity is not None
        else None
    )

    explanation_json = det.explanation.model_dump()
    explanation_json["semantic"] = sem.model_dump()
    if sem.score_change_reason:
        explanation_json["score_change_reason"] = sem.score_change_reason
    if scoring_method == "hybrid":
        explanation_json["note"] = (
            "Hybrid compatibility score combining deterministic evidence with local "
            "semantic similarity. It does not prove proficiency or hiring probability."
        )

    return PreparedMatchFields(
        overall_score=to_decimal_score(hybrid_res.hybrid_score),
        deterministic_score=to_decimal_score(det.overall_score),
        semantic_score=to_decimal_score(sem_score_100),
        match_category=hybrid_res.hybrid_category,
        completeness_score=to_decimal_score(det.completeness_score) or Decimal("0.00"),
        dimension_scores={k: v.model_dump() for k, v in det.dimension_scores.items()},
        explanation=explanation_json,
        algorithm_version=det.algorithm_version,
        scoring_method=scoring_method,
        hybrid_version=HYBRID_VERSION if semantic_config.enabled else None,
        semantic_enabled=semantic_config.enabled,
        semantic_status=sem.status,
        semantic_model_name=sem.model_name if semantic_config.enabled else None,
        semantic_model_version=sem.model_version if semantic_config.enabled else None,
        semantic_fallback_reason=fallback_reason,
    )


def apply_fields_to_match(match_row: CandidateJobMatch, fields: PreparedMatchFields) -> bool:
    """Update match row only if any computed field or provenance changed."""
    pairs = (
        ("overall_score", fields.overall_score),
        ("deterministic_score", fields.deterministic_score),
        ("semantic_score", fields.semantic_score),
        ("match_category", fields.match_category),
        ("completeness_score", fields.completeness_score),
        ("dimension_scores", fields.dimension_scores),
        ("explanation", fields.explanation),
        ("algorithm_version", fields.algorithm_version),
        ("scoring_method", fields.scoring_method),
        ("hybrid_version", fields.hybrid_version),
        ("semantic_enabled", fields.semantic_enabled),
        ("semantic_status", fields.semantic_status),
        ("semantic_model_name", fields.semantic_model_name),
        ("semantic_model_version", fields.semantic_model_version),
        ("semantic_fallback_reason", fields.semantic_fallback_reason),
    )
    if all(getattr(match_row, attr) == val for attr, val in pairs):
        return False
    for attr, val in pairs:
        setattr(match_row, attr, val)
    return True
