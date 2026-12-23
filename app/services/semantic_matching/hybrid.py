from __future__ import annotations

from dataclasses import dataclass

from app.models.enums import MatchCategory
from app.services.job_matching.config import DEFAULT_MATCHING_CONFIG, MatchingConfig
from app.services.job_matching.engine import (
    CandidateMatchInput,
    JobMatchInput,
    MatchEvaluationResult,
    _classify_score,
    evaluate_candidate_job_match,
)
from app.services.semantic_matching.embedding_service import EmbeddingService
from app.services.semantic_matching.model_manager import (
    EmbeddingBackend,
    SemanticDependencyMissingError,
    SemanticModelError,
    SemanticModelNotInstalledError,
)
from app.services.semantic_matching.schemas import (
    DeterministicAlignment,
    SemanticMatchAssessment,
    SemanticPairEvidence,
)
from app.services.semantic_matching.semantic_config import (
    DEFAULT_SEMANTIC_CONFIG,
    SemanticConfig,
)
from app.services.semantic_matching.similarity import (
    classify_similarity,
    cosine_similarity,
    prepare_text,
    shorten_excerpt,
)

# Hard constraint dimensions that semantic similarity MUST NEVER override.
_HARD_CONSTRAINT_DIMS = ("location_work_mode", "employment_type", "education")
HYBRID_VERSION = "hybrid_v1"


@dataclass(frozen=True)
class HybridMatchResult:
    """Combined output preserving the untouched deterministic baseline and semantic layer."""

    deterministic_result: MatchEvaluationResult
    semantic_assessment: SemanticMatchAssessment
    hybrid_score: float | None
    hybrid_category: MatchCategory
    semantic_weight_applied: float
    notes: list[str]


def build_candidate_sections(candidate: CandidateMatchInput) -> dict[str, str]:
    title_parts = [p for p in [candidate.headline, *candidate.desired_roles] if p]
    skills_text = ", ".join(s for s in candidate.skills if s.strip())
    exp_text = "; ".join(
        f"{e.title or ''} ({e.date_range or ''})".strip()
        for e in candidate.experience
        if (e.title or "").strip()
    )
    projects_text = "; ".join(p.strip() for p in candidate.projects if p.strip())
    overall_parts = [
        candidate.headline or "",
        candidate.summary or "",
        f"Skills: {skills_text}" if skills_text else "",
        f"Experience: {exp_text}" if exp_text else "",
        f"Projects: {projects_text}" if projects_text else "",
    ]
    return {
        "title": " | ".join(title_parts),
        "skills": skills_text,
        "experience": exp_text or (candidate.summary or ""),
        "projects": projects_text,
        "overall": ". ".join(p for p in overall_parts if p),
    }


def build_job_sections(job: JobMatchInput) -> dict[str, str]:
    skills_text = ", ".join(s for s in job.required_skills if s.strip())
    overall_parts = [
        job.title,
        f"Required skills: {skills_text}" if skills_text else "",
        job.description or "",
    ]
    return {
        "title": job.title,
        "skills": skills_text,
        "experience": job.description or "",
        "projects": job.description or "",
        "overall": ". ".join(p for p in overall_parts if p),
    }


def rescale_similarity_to_100(similarity: float, config: SemanticConfig) -> float:
    """Rescale anisotropic BGE cosine similarity into a calibrated [0, 100] score.

    On BAAI/bge-small-en-v1.5, unrelated pairs averaged ~0.47 and strong pairs
    averaged ~0.76, so raw `sim * 100` would over-score unrelated jobs.
    """
    span = config.similarity_ceiling - config.similarity_floor
    if span <= 0:
        return round(max(0.0, min(1.0, similarity)) * 100.0, 2)
    normalized = (similarity - config.similarity_floor) / span
    return round(max(0.0, min(1.0, normalized)) * 100.0, 2)


def _check_alignment(
    det_res: MatchEvaluationResult,
    overall_sim: float | None,
    config: SemanticConfig,
) -> DeterministicAlignment:
    if overall_sim is None:
        return "unavailable"
    has_hard_mismatch = any(
        det_res.dimension_scores[d].status == "mismatch"
        for d in _HARD_CONSTRAINT_DIMS
        if d in det_res.dimension_scores
    )
    if has_hard_mismatch and overall_sim >= config.moderate_threshold:
        return "conflicts"
    if det_res.overall_score is None:
        return "neutral"
    scaled_sim = rescale_similarity_to_100(overall_sim, config)
    if overall_sim >= config.moderate_threshold and det_res.overall_score >= 60.0:
        return "supports"
    if overall_sim < config.weak_threshold and det_res.overall_score < 50.0:
        return "supports"
    if abs(scaled_sim - det_res.overall_score) >= 35.0:
        return "conflicts"
    return "neutral"


def evaluate_semantic_similarity(
    candidate: CandidateMatchInput,
    job: JobMatchInput,
    *,
    deterministic_result: MatchEvaluationResult | None = None,
    embedding_service: EmbeddingService | None = None,
    config: SemanticConfig = DEFAULT_SEMANTIC_CONFIG,
    backend: EmbeddingBackend | None = None,
) -> SemanticMatchAssessment:
    """Compute local semantic evidence without modifying deterministic scoring.

    Never silently substitutes keyword scores if disabled or missing.
    """
    if not config.enabled:
        return SemanticMatchAssessment(
            status="disabled",
            model_name=config.model_name,
            model_version=config.model_version,
            deterministic_alignment="unavailable",
            limitations=["Semantic matching is disabled by configuration."],
        )

    service = embedding_service or EmbeddingService(config=config)
    cand_sections = build_candidate_sections(candidate)
    job_sections = build_job_sections(job)

    categories = ("title", "skills", "experience", "projects", "overall")
    texts_to_embed: list[str] = []
    for cat in categories:
        texts_to_embed.append(prepare_text(cand_sections[cat], config.max_input_chars))
        texts_to_embed.append(prepare_text(job_sections[cat], config.max_input_chars))

    try:
        vectors = service.embed_texts(texts_to_embed, backend=backend)
    except (SemanticDependencyMissingError, SemanticModelNotInstalledError) as exc:
        return SemanticMatchAssessment(
            status="model_not_installed",
            model_name=config.model_name,
            model_version=config.model_version,
            deterministic_alignment="unavailable",
            limitations=["Local embedding model is not installed; semantic scoring skipped."],
            error_detail=str(exc),
        )
    except SemanticModelError as exc:
        return SemanticMatchAssessment(
            status="error",
            model_name=config.model_name,
            model_version=config.model_version,
            deterministic_alignment="unavailable",
            limitations=["Local embedding model failed to initialize; semantic scoring skipped."],
            error_detail=str(exc),
        )
    except Exception as exc:
        return SemanticMatchAssessment(
            status="error",
            model_name=config.model_name,
            model_version=config.model_version,
            deterministic_alignment="unavailable",
            limitations=["Unexpected semantic inference failure; semantic scoring skipped."],
            error_detail=f"Inference error: {type(exc).__name__}",
        )

    relationship_scores: dict[str, float | None] = {}
    evidence: list[SemanticPairEvidence] = []
    for idx, cat in enumerate(categories):
        vec_c = vectors[idx * 2]
        vec_j = vectors[idx * 2 + 1]
        sim = cosine_similarity(vec_c, vec_j) if vec_c and vec_j else None
        relationship_scores[cat] = sim
        evidence.append(
            SemanticPairEvidence(
                category=cat,  # type: ignore[arg-type]
                similarity_score=sim,
                label=classify_similarity(sim, config),
                candidate_excerpt=shorten_excerpt(cand_sections[cat], 160),
                job_excerpt=shorten_excerpt(job_sections[cat], 160),
            )
        )

    overall_sim = relationship_scores.get("overall")
    limitations = [
        "Embedding cosine similarity measures topical/conceptual closeness, not verified proficiency or hiring probability.",
        "Semantic similarity cannot override explicit hard constraints (location, work mode, employment type, education).",
    ]
    if overall_sim is None:
        limitations.append("Insufficient candidate or job text for overall semantic comparison.")

    alignment: DeterministicAlignment = (
        _check_alignment(deterministic_result, overall_sim, config)
        if deterministic_result is not None
        else "unavailable"
    )

    return SemanticMatchAssessment(
        status="available",
        model_name=config.model_name,
        model_version=config.model_version,
        overall_similarity=overall_sim,
        relationship_scores=relationship_scores,
        evidence=evidence,
        deterministic_alignment=alignment,
        limitations=limitations,
    )


def evaluate_hybrid_match(
    candidate: CandidateMatchInput,
    job: JobMatchInput,
    *,
    matching_config: MatchingConfig = DEFAULT_MATCHING_CONFIG,
    semantic_config: SemanticConfig = DEFAULT_SEMANTIC_CONFIG,
    embedding_service: EmbeddingService | None = None,
    backend: EmbeddingBackend | None = None,
) -> HybridMatchResult:
    """Evaluate baseline deterministic match plus optional local semantic evidence.

    Hard constraints (location/work mode, employment type, education) are never
    overridden by semantic similarity. When semantic matching is disabled or
    unavailable, the deterministic baseline is returned untouched and the
    semantic status explicitly reports why.
    """
    det_res = evaluate_candidate_job_match(candidate, job, config=matching_config)
    sem_res = evaluate_semantic_similarity(
        candidate,
        job,
        deterministic_result=det_res,
        embedding_service=embedding_service,
        config=semantic_config,
        backend=backend,
    )

    notes: list[str] = []
    if sem_res.status != "available" or sem_res.overall_similarity is None:
        notes.append(
            f"Semantic layer status='{sem_res.status}'; deterministic baseline preserved unchanged."
        )
        return HybridMatchResult(
            deterministic_result=det_res,
            semantic_assessment=sem_res,
            hybrid_score=det_res.overall_score,
            hybrid_category=det_res.match_category,
            semantic_weight_applied=0.0,
            notes=notes,
        )

    sem_score_100 = rescale_similarity_to_100(sem_res.overall_similarity, semantic_config)
    weight = max(0.0, min(0.5, semantic_config.hybrid_semantic_weight))

    has_hard_mismatch = any(
        det_res.dimension_scores[d].status == "mismatch"
        for d in _HARD_CONSTRAINT_DIMS
        if d in det_res.dimension_scores
    )

    if det_res.overall_score is None:
        reason = "Deterministic baseline lacks sufficient evidence; semantic score is advisory only."
        notes.append(reason)
        return HybridMatchResult(
            deterministic_result=det_res,
            semantic_assessment=sem_res.model_copy(
                update={"score_delta": 0.0, "score_change_reason": reason}
            ),
            hybrid_score=None,
            hybrid_category=MatchCategory.INSUFFICIENT_DATA,
            semantic_weight_applied=0.0,
            notes=notes,
        )

    if has_hard_mismatch:
        reason = (
            "Explicit hard-constraint mismatch detected; semantic similarity was capped "
            "and cannot override deterministic constraints."
        )
        notes.append(reason)
        return HybridMatchResult(
            deterministic_result=det_res,
            semantic_assessment=sem_res.model_copy(
                update={"score_delta": 0.0, "score_change_reason": reason}
            ),
            hybrid_score=det_res.overall_score,
            hybrid_category=det_res.match_category,
            semantic_weight_applied=0.0,
            notes=notes,
        )

    hybrid_score = round((1.0 - weight) * det_res.overall_score + weight * sem_score_100, 2)
    delta = round(hybrid_score - det_res.overall_score, 2)
    reason = (
        f"Blended deterministic ({det_res.overall_score:.2f} x {(1.0 - weight) * 100:.0f}%) "
        f"and calibrated semantic ({sem_score_100:.2f} x {weight * 100:.0f}%); "
        f"delta={delta:+.2f}."
    )
    notes.append(reason)
    return HybridMatchResult(
        deterministic_result=det_res,
        semantic_assessment=sem_res.model_copy(
            update={"score_delta": delta, "score_change_reason": reason}
        ),
        hybrid_score=hybrid_score,
        hybrid_category=_classify_score(hybrid_score, matching_config),
        semantic_weight_applied=weight,
        notes=notes,
    )
