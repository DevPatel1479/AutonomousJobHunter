from __future__ import annotations

from dataclasses import dataclass

from app.services.semantic_matching.embedding_service import EmbeddingService
from app.services.semantic_matching.evaluation import (
    BinaryMetrics,
    _binary_metrics,
    keyword_jaccard_similarity,
    spearman_correlation,
)
from app.services.semantic_matching.evaluation_dataset import EvaluationPair
from app.services.semantic_matching.hybrid import rescale_similarity_to_100
from app.services.semantic_matching.model_manager import EmbeddingBackend
from app.services.semantic_matching.schemas import SemanticRelevanceLabel
from app.services.semantic_matching.semantic_config import (
    DEFAULT_SEMANTIC_CONFIG,
    SemanticConfig,
)
from app.services.semantic_matching.similarity import cosine_similarity

_ORDINAL_MAP: dict[SemanticRelevanceLabel, float] = {
    "unrelated": 0.0,
    "weak": 1.0,
    "moderate": 2.0,
    "strong": 3.0,
}


@dataclass(frozen=True)
class ThreeWayReport:
    split_name: str
    total_pairs: int
    scored_pairs: int
    insufficient_pairs: int
    keyword_spearman: float | None
    semantic_spearman: float | None
    hybrid_spearman: float | None
    keyword_metrics: BinaryMetrics
    semantic_metrics: BinaryMetrics
    hybrid_metrics: BinaryMetrics
    category_f1: dict[str, dict[str, float]]
    threshold_sensitivity: dict[str, BinaryMetrics]
    semantic_false_positives: list[str]
    semantic_false_negatives: list[str]
    hybrid_false_positives: list[str]
    hybrid_false_negatives: list[str]


def _hybrid_blend(kw: float, sem: float, config: SemanticConfig) -> float:
    """Blend normalized keyword baseline (0..100) and calibrated semantic score (0..100)."""
    kw_100 = min(100.0, kw * 400.0)  # Jaccard ~0.25 ~= strong lexical overlap
    sem_100 = rescale_similarity_to_100(sem, config)
    w = config.hybrid_semantic_weight
    return round((1.0 - w) * kw_100 + w * sem_100, 2)


def run_three_way_evaluation(
    split_name: str,
    dataset: tuple[EvaluationPair, ...],
    embedding_service: EmbeddingService,
    *,
    config: SemanticConfig = DEFAULT_SEMANTIC_CONFIG,
    backend: EmbeddingBackend | None = None,
    keyword_threshold: float = 0.15,
    semantic_threshold: float = 0.65,
    hybrid_threshold: float = 20.0,
    hybrid_semantic_weight: float = 0.50,
) -> ThreeWayReport:
    """Compare keyword baseline, semantic-only, and hybrid scoring on a labeled split."""
    cand_texts = [p.candidate_text for p in dataset]
    job_texts = [p.job_text for p in dataset]
    all_vecs = embedding_service.embed_texts(cand_texts + job_texts, backend=backend)
    n = len(dataset)
    cand_vecs, job_vecs = all_vecs[:n], all_vecs[n:]

    blend_cfg = SemanticConfig(
        enabled=True,
        similarity_floor=config.similarity_floor,
        similarity_ceiling=config.similarity_ceiling,
        hybrid_semantic_weight=hybrid_semantic_weight,
    )

    ord_labels: list[float] = []
    kw_scores: list[float] = []
    sem_scores: list[float] = []
    hyb_scores: list[float] = []
    kw_pairs: list[tuple[float, SemanticRelevanceLabel]] = []
    sem_pairs: list[tuple[float, SemanticRelevanceLabel]] = []
    hyb_pairs: list[tuple[float, SemanticRelevanceLabel]] = []
    by_cat: dict[str, dict[str, list[tuple[float, SemanticRelevanceLabel]]]] = {}
    insufficient = 0
    sem_fp: list[str] = []
    sem_fn: list[str] = []
    hyb_fp: list[str] = []
    hyb_fn: list[str] = []

    for idx, pair in enumerate(dataset):
        if pair.expected_label == "insufficient_evidence":
            insufficient += 1
            continue
        sem = (
            cosine_similarity(cand_vecs[idx], job_vecs[idx])
            if cand_vecs[idx] and job_vecs[idx]
            else None
        )
        kw = keyword_jaccard_similarity(pair.candidate_text, pair.job_text)
        if sem is None or kw is None:
            continue
        hyb = _hybrid_blend(kw, sem, blend_cfg)
        label = pair.expected_label
        is_pos = label in {"strong", "moderate"}

        ord_labels.append(_ORDINAL_MAP[label])
        kw_scores.append(kw)
        sem_scores.append(sem)
        hyb_scores.append(hyb)
        kw_pairs.append((kw, label))
        sem_pairs.append((sem, label))
        hyb_pairs.append((hyb, label))

        cat_bucket = by_cat.setdefault(pair.category, {"kw": [], "sem": [], "hyb": []})
        cat_bucket["kw"].append((kw, label))
        cat_bucket["sem"].append((sem, label))
        cat_bucket["hyb"].append((hyb, label))

        if not is_pos and sem >= semantic_threshold:
            sem_fp.append(pair.pair_id)
        if is_pos and sem < semantic_threshold:
            sem_fn.append(pair.pair_id)
        if not is_pos and hyb >= hybrid_threshold:
            hyb_fp.append(pair.pair_id)
        if is_pos and hyb < hybrid_threshold:
            hyb_fn.append(pair.pair_id)

    cat_f1 = {
        cat: {
            "keyword": _binary_metrics(vals["kw"], keyword_threshold).f1,
            "semantic": _binary_metrics(vals["sem"], semantic_threshold).f1,
            "hybrid": _binary_metrics(vals["hyb"], hybrid_threshold).f1,
        }
        for cat, vals in by_cat.items()
    }
    sensitivity = {
        f"{th:.2f}": _binary_metrics(sem_pairs, th)
        for th in (0.55, 0.60, 0.65, 0.70, 0.75)
    }

    return ThreeWayReport(
        split_name=split_name,
        total_pairs=len(dataset),
        scored_pairs=len(ord_labels),
        insufficient_pairs=insufficient,
        keyword_spearman=spearman_correlation(kw_scores, ord_labels),
        semantic_spearman=spearman_correlation(sem_scores, ord_labels),
        hybrid_spearman=spearman_correlation(hyb_scores, ord_labels),
        keyword_metrics=_binary_metrics(kw_pairs, keyword_threshold),
        semantic_metrics=_binary_metrics(sem_pairs, semantic_threshold),
        hybrid_metrics=_binary_metrics(hyb_pairs, hybrid_threshold),
        category_f1=cat_f1,
        threshold_sensitivity=sensitivity,
        semantic_false_positives=sem_fp,
        semantic_false_negatives=sem_fn,
        hybrid_false_positives=hyb_fp,
        hybrid_false_negatives=hyb_fn,
    )
