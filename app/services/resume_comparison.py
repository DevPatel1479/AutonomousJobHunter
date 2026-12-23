from __future__ import annotations

import difflib
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

ComparisonClassification = Literal[
    "identical_content",
    "formatting_only",
    "content_changed",
    "not_comparable",
]

# Dedicated bullet glyphs (always treated as list markers at the start of a line).
_DEDICATED_BULLETS = (
    "\u2022",  # •
    "\u00b7",  # ·
    "\u2023",  # ‣
    "\u25aa",  # ▪
    "\u25e6",  # ◦
    "\u2219",  # ∙
    "\u25cf",  # ●
    "\uf0b7",  # Symbol font bullet
    "\uf0a7",  # Symbol font square
    "\uf0d8",  # Symbol font arrow
    "\u2043",  # ⁃
)
_DEDICATED_BULLET_RE = re.compile(
    rf"^[\s]*[{re.escape(''.join(_DEDICATED_BULLETS))}][\s]*"
)
# ASCII/dash list markers (require trailing whitespace to avoid matching "-5%" etc.).
_ASCII_BULLET_RE = re.compile(r"^[\s]*[-*+][\s]+")
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\f\v]+")

_UNICODE_PUNCTUATION_MAP = str.maketrans(
    {
        "\u00a0": " ",  # non-breaking space
        "\u2018": "'",  # left single quote
        "\u2019": "'",  # right single quote
        "\u201c": '"',  # left double quote
        "\u201d": '"',  # right double quote
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2212": "-",  # minus sign
    }
)


@dataclass(frozen=True)
class TextComparisonResult:
    """Deterministic result of comparing two extracted resume texts."""

    classification: ComparisonClassification
    base_content_hash: str | None
    target_content_hash: str | None
    base_text_available: bool
    target_text_available: bool
    added_lines: int
    removed_lines: int
    changed_line_count: int
    similarity_ratio: float | None


def normalize_text_for_comparison(text: str) -> str:
    """Canonicalize extracted text for deterministic content comparison.

    Handles Unicode normalization (NFKC + smart punctuation), line endings,
    invisible characters, repeated spaces/blank lines, and common bullet styles.
    """
    if not text:
        return ""

    # NFKC collapses compatibility variants (e.g., ligatures, composed/decomposed forms).
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.translate(_UNICODE_PUNCTUATION_MAP)
    cleaned = _INVISIBLE_CHARS_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    normalized_lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        if _DEDICATED_BULLET_RE.match(raw_line):
            line = _DEDICATED_BULLET_RE.sub("- ", raw_line, count=1)
        elif _ASCII_BULLET_RE.match(raw_line):
            line = _ASCII_BULLET_RE.sub("- ", raw_line, count=1)
        else:
            line = raw_line

        line = _HORIZONTAL_SPACE_RE.sub(" ", line).strip()
        if line:
            normalized_lines.append(line)

    return "\n".join(normalized_lines)


def compute_content_hash(normalized_text: str) -> str:
    """Return the SHA-256 hex digest of normalized extracted resume text."""
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def compare_extracted_texts(
    base_text: str | None,
    target_text: str | None,
) -> TextComparisonResult:
    """Compare two extracted resume texts and classify their difference.

    Never reads files, accesses the database, or logs resume contents.
    """
    base_raw = base_text or ""
    target_raw = target_text or ""

    base_norm = normalize_text_for_comparison(base_raw)
    target_norm = normalize_text_for_comparison(target_raw)

    base_available = bool(base_norm)
    target_available = bool(target_norm)

    base_hash = compute_content_hash(base_norm) if base_available else None
    target_hash = compute_content_hash(target_norm) if target_available else None

    if not base_available or not target_available:
        return TextComparisonResult(
            classification="not_comparable",
            base_content_hash=base_hash,
            target_content_hash=target_hash,
            base_text_available=base_available,
            target_text_available=target_available,
            added_lines=0,
            removed_lines=0,
            changed_line_count=0,
            similarity_ratio=None,
        )

    if base_raw == target_raw:
        return TextComparisonResult(
            classification="identical_content",
            base_content_hash=base_hash,
            target_content_hash=target_hash,
            base_text_available=True,
            target_text_available=True,
            added_lines=0,
            removed_lines=0,
            changed_line_count=0,
            similarity_ratio=1.0,
        )

    if base_hash == target_hash:
        return TextComparisonResult(
            classification="formatting_only",
            base_content_hash=base_hash,
            target_content_hash=target_hash,
            base_text_available=True,
            target_text_available=True,
            added_lines=0,
            removed_lines=0,
            changed_line_count=0,
            similarity_ratio=1.0,
        )

    base_lines = base_norm.split("\n")
    target_lines = target_norm.split("\n")

    added_lines = 0
    removed_lines = 0
    for diff_line in difflib.ndiff(base_lines, target_lines):
        if diff_line.startswith("+ "):
            added_lines += 1
        elif diff_line.startswith("- "):
            removed_lines += 1

    similarity_ratio = round(
        difflib.SequenceMatcher(None, base_lines, target_lines).ratio(),
        4,
    )

    return TextComparisonResult(
        classification="content_changed",
        base_content_hash=base_hash,
        target_content_hash=target_hash,
        base_text_available=True,
        target_text_available=True,
        added_lines=added_lines,
        removed_lines=removed_lines,
        changed_line_count=added_lines + removed_lines,
        similarity_ratio=similarity_ratio,
    )
