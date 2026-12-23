from __future__ import annotations

import math
import re
import unicodedata

from app.services.semantic_matching.semantic_config import (
    DEFAULT_SEMANTIC_CONFIG,
    SemanticConfig,
)
from app.services.semantic_matching.schemas import SemanticRelevanceLabel

_SPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def prepare_text(text: object, max_chars: int = 2000) -> str:
    """Sanitize, normalize, and safely truncate input text for embedding.

    Handles None, non-string values, control chars, excessive whitespace, and
    enforces max_chars without splitting words awkwardly when avoidable.
    """
    if not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFKC", text).replace("\u00a0", " ")
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""
    if max_chars > 0 and len(cleaned) > max_chars:
        truncated = cleaned[:max_chars]
        last_space = truncated.rfind(" ")
        if last_space >= max_chars // 2:
            truncated = truncated[:last_space]
        return truncated.strip()
    return cleaned


def shorten_excerpt(text: str | None, max_chars: int = 160) -> str | None:
    """Return a bounded snippet suitable for explanations (never full resume text)."""
    full = prepare_text(text, max_chars=0)
    if not full:
        return None
    if len(full) <= max_chars:
        return full
    prepared = prepare_text(full, max_chars=max_chars)
    return prepared.rstrip(" .,;:") + "…"


def normalize_vector(vector: list[float] | tuple[float, ...]) -> list[float]:
    """Return an L2-normalized dense vector; returns [] for empty/zero/invalid vectors."""
    if not vector:
        return []
    vals: list[float] = []
    sq_sum = 0.0
    for item in vector:
        try:
            f = float(item)
        except (TypeError, ValueError):
            return []
        if not math.isfinite(f):
            return []
        vals.append(f)
        sq_sum += f * f
    norm = math.sqrt(sq_sum)
    if norm <= 0.0:
        return []
    return [v / norm for v in vals]


def cosine_similarity(
    vec_a: list[float] | tuple[float, ...],
    vec_b: list[float] | tuple[float, ...],
) -> float | None:
    """Compute cosine similarity safely on normalized vectors, clamped to [-1, 1]."""
    norm_a = normalize_vector(vec_a)
    norm_b = normalize_vector(vec_b)
    if not norm_a or not norm_b or len(norm_a) != len(norm_b):
        return None
    dot = sum(a * b for a, b in zip(norm_a, norm_b, strict=True))
    return round(max(-1.0, min(1.0, dot)), 6)


def classify_similarity(
    score: float | None,
    config: SemanticConfig = DEFAULT_SEMANTIC_CONFIG,
) -> SemanticRelevanceLabel:
    """Map a cosine similarity score into a discrete qualitative label."""
    if score is None:
        return "insufficient_evidence"
    if score >= config.strong_threshold:
        return "strong"
    if score >= config.moderate_threshold:
        return "moderate"
    if score >= config.weak_threshold:
        return "weak"
    return "unrelated"
