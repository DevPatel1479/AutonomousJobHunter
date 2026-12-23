from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

from app.services.semantic_matching.embedding_service import EmbeddingService
from app.services.semantic_matching.evaluation_dataset import (
    EVALUATION_DATASET,
    EvaluationPair,
)
from app.services.semantic_matching.model_manager import EmbeddingBackend
from app.services.semantic_matching.schemas import SemanticRelevanceLabel

_ORDINAL_MAP: dict[SemanticRelevanceLabel, float] = {
    "unrelated": 0.0,
    "weak": 1.0,
    "moderate": 2.0,
    "strong": 3.0,
}

_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
        "is", "it", "of", "on", "or", "the", "to", "with", "using", "built",
        "build", "work", "experience", "strong", "modern", "looking", "role",
        "during", "several", "must", "have", "high", "low", "small", "basic",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9+#.]{2,}")


def keyword_jaccard_similarity(text_a: str, text_b: str) -> float | None:
    """Simple deterministic keyword-overlap baseline (Jaccard similarity)."""
    def _toks(raw: str) -> set[str]:
        if not raw or not raw.strip():
            return set()
        cleaned = unicodedata.normalize("NFKC", raw).lower()
        return {
            t.strip(".")
            for t in _TOKEN_RE.findall(cleaned)
            if len(t.strip(".")) >= 2 and t.strip(".") not in _STOP_WORDS
        }

    ta, tb = _toks(text_a), _toks(text_b)
    if not ta or not tb:
        return None
    return round(len(ta & tb) / len(ta | tb), 6)


def _rank_average(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 4)


def spearman_correlation(xs: list[float], ys: list[float]) -> float | None:
    """Compute Spearman rank correlation without requiring scipy."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson(_rank_average(xs), _rank_average(ys))


@dataclass(frozen=True)
class BinaryMetrics:
    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class PairEvaluationRow:
    pair_id: str
    category: str
    expected_label: SemanticRelevanceLabel
    semantic_score: float | None
    keyword_score: float | None
    rationale: str


@dataclass(frozen=True)
class EvaluationReport:
    model_name: str
    total_pairs: int
    scored_pairs: int
    insufficient_pairs: int
    semantic_spearman: float | None
    keyword_spearman: float | None
    semantic_mean_by_label: dict[str, float]
    keyword_mean_by_label: dict[str, float]
    semantic_separation_gap: float | None
    keyword_separation_gap: float | None
    semantic_binary: BinaryMetrics
    keyword_binary: BinaryMetrics
    improved_over_keyword: list[str]
    semantic_false_positives: list[str]
    rows: list[PairEvaluationRow]


def _binary_metrics(
    scores_and_labels: list[tuple[float, SemanticRelevanceLabel]],
    threshold: float,
) -> BinaryMetrics:
    tp = fp = fn = tn = 0
    for score, label in scores_and_labels:
        pred_pos = score >= threshold
        actual_pos = label in {"strong", "moderate"}
        if pred_pos and actual_pos:
            tp += 1
        elif pred_pos and not actual_pos:
            fp += 1
        elif not pred_pos and actual_pos:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return BinaryMetrics(
        threshold=threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )


def evaluate_dataset(
    embedding_service: EmbeddingService,
    *,
    dataset: tuple[EvaluationPair, ...] = EVALUATION_DATASET,
    semantic_threshold: float = 0.65,
    keyword_threshold: float = 0.15,
    backend: EmbeddingBackend | None = None,
) -> EvaluationReport:
    """Evaluate semantic embeddings against the deterministic keyword baseline."""
    cand_texts = [p.candidate_text for p in dataset]
    job_texts = [p.job_text for p in dataset]
    all_vecs = embedding_service.embed_texts(cand_texts + job_texts, backend=backend)
    n = len(dataset)
    cand_vecs = all_vecs[:n]
    job_vecs = all_vecs[n:]

    from app.services.semantic_matching.similarity import cosine_similarity

    rows: list[PairEvaluationRow] = []
    sem_scores: list[float] = []
    kw_scores: list[float] = []
    ord_labels: list[float] = []
    sem_bin_pairs: list[tuple[float, SemanticRelevanceLabel]] = []
    kw_bin_pairs: list[tuple[float, SemanticRelevanceLabel]] = []
    sem_by_label: dict[str, list[float]] = {}
    kw_by_label: dict[str, list[float]] = {}
    insufficient_pairs = 0
    improved: list[str] = []
    false_positives: list[str] = []

    for idx, pair in enumerate(dataset):
        sem = (
            cosine_similarity(cand_vecs[idx], job_vecs[idx])
            if cand_vecs[idx] and job_vecs[idx]
            else None
        )
        kw = keyword_jaccard_similarity(pair.candidate_text, pair.job_text)
        rows.append(
            PairEvaluationRow(
                pair_id=pair.pair_id,
                category=pair.category,
                expected_label=pair.expected_label,
                semantic_score=sem,
                keyword_score=kw,
                rationale=pair.rationale,
            )
        )
        if pair.expected_label == "insufficient_evidence":
            insufficient_pairs += 1
            continue

        if sem is None or kw is None:
            continue

        ord_labels.append(_ORDINAL_MAP[pair.expected_label])
        sem_scores.append(sem)
        kw_scores.append(kw)
        sem_bin_pairs.append((sem, pair.expected_label))
        kw_bin_pairs.append((kw, pair.expected_label))
        sem_by_label.setdefault(pair.expected_label, []).append(sem)
        kw_by_label.setdefault(pair.expected_label, []).append(kw)

        if (
            pair.expected_label in {"strong", "moderate"}
            and sem >= semantic_threshold
            and kw < keyword_threshold
        ):
            improved.append(pair.pair_id)
        if (
            pair.expected_label in {"weak", "unrelated"}
            and sem >= semantic_threshold
        ):
            false_positives.append(pair.pair_id)

    sem_means = {k: round(sum(v) / len(v), 4) for k, v in sem_by_label.items()}
    kw_means = {k: round(sum(v) / len(v), 4) for k, v in kw_by_label.items()}

    sem_gap = (
        round(sem_means["strong"] - sem_means["unrelated"], 4)
        if "strong" in sem_means and "unrelated" in sem_means
        else None
    )
    kw_gap = (
        round(kw_means["strong"] - kw_means["unrelated"], 4)
        if "strong" in kw_means and "unrelated" in kw_means
        else None
    )

    return EvaluationReport(
        model_name=embedding_service.config.model_name,
        total_pairs=len(dataset),
        scored_pairs=len(ord_labels),
        insufficient_pairs=insufficient_pairs,
        semantic_spearman=spearman_correlation(sem_scores, ord_labels),
        keyword_spearman=spearman_correlation(kw_scores, ord_labels),
        semantic_mean_by_label=sem_means,
        keyword_mean_by_label=kw_means,
        semantic_separation_gap=sem_gap,
        keyword_separation_gap=kw_gap,
        semantic_binary=_binary_metrics(sem_bin_pairs, semantic_threshold),
        keyword_binary=_binary_metrics(kw_bin_pairs, keyword_threshold),
        improved_over_keyword=improved,
        semantic_false_positives=false_positives,
        rows=rows,
    )
