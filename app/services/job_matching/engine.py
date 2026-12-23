from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.models.enums import EmploymentType, MatchCategory, WorkMode
from app.schemas.match import DimensionEvaluation, MatchExplanation
from app.services.job_matching.config import DEFAULT_MATCHING_CONFIG, MatchingConfig

# Curated conservative technology aliases (lowercase canonical -> known aliases).
# Intentionally avoids false equivalences (e.g., java != javascript, c != c++).
_SKILL_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "javascript": ("javascript", "js", "ecmascript", "es6"),
    "typescript": ("typescript", "ts"),
    "python": ("python", "python3", "py"),
    "postgresql": ("postgresql", "postgres", "psql"),
    "kubernetes": ("kubernetes", "k8s"),
    "node.js": ("node.js", "nodejs", "node js"),
    "react": ("react", "reactjs", "react.js"),
    "next.js": ("next.js", "nextjs", "next js"),
    "vue.js": ("vue.js", "vuejs", "vue"),
    "angular": ("angular", "angularjs"),
    "rest api": ("rest api", "rest apis", "restful api", "restful apis", "rest"),
    "graphql": ("graphql", "gql"),
    "amazon web services": ("amazon web services", "aws"),
    "google cloud": ("google cloud", "google cloud platform", "gcp"),
    "microsoft azure": ("microsoft azure", "azure"),
    "scikit-learn": ("scikit-learn", "sklearn"),
    "c++": ("c++", "cpp"),
    "c#": ("c#", "csharp"),
    "golang": ("golang", "go"),
    "ci/cd": ("ci/cd", "cicd", "ci cd"),
    "docker": ("docker", "dockerfile"),
    "git": ("git", "github", "gitlab"),
    "fastapi": ("fastapi", "fast api"),
    "sqlalchemy": ("sqlalchemy", "sql alchemy"),
    "django": ("django", "drf", "django rest framework"),
    "flutter": ("flutter",),
    "dart": ("dart",),
}

_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical
    for canonical, aliases in _SKILL_ALIAS_GROUPS.items()
    for alias in aliases
}

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "in", "is", "it", "of", "on", "or", "our", "that", "the", "this",
        "to", "we", "will", "with", "you", "your", "about", "role", "team",
        "work", "working", "experience", "years", "year", "strong", "using",
        "build", "building", "ability", "skills", "looking", "join", "who",
        "what", "their", "them", "more", "than", "into", "across", "within",
    }
)

_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_NON_FULL_TIME_ROLE_RE = re.compile(
    r"\b(?:intern|internship|freelance|freelancer|volunteer|student|apprentice)\b",
    re.IGNORECASE,
)

_DEGREE_PATTERNS: tuple[tuple[int, str, re.Pattern[str]], ...] = (
    (4, "doctorate", re.compile(r"\b(?:ph\.?d\.?|doctorate|doctoral)\b", re.IGNORECASE)),
    (
        3,
        "master",
        re.compile(r"\b(?:master(?:'s)?|m\.?s\.?c?\.?|m\.?tech\.?|m\.?b\.?a\.?|m\.?e\.?|m\.?a\.?)\b", re.IGNORECASE),
    ),
    (
        2,
        "bachelor",
        re.compile(r"\b(?:bachelor(?:'s)?|b\.?s\.?c?\.?|b\.?tech\.?|b\.?e\.?|b\.?a\.?)\b", re.IGNORECASE),
    ),
    (1, "diploma", re.compile(r"\b(?:associate(?:'s)?|diploma)\b", re.IGNORECASE)),
)

_TOKEN_RE = re.compile(r"[a-z0-9+#.]{2,}")
_SPACE_RE = re.compile(r"\s+")
_RANGE_SPLIT_RE = re.compile(r"\s*(?:-|–|—|\bto\b)\s*", re.IGNORECASE)
_GLOBAL_REMOTE_GEO_RE = re.compile(
    r"\b(?:anywhere|worldwide|global|remote)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CandidateExperienceInput:
    title: str | None = None
    date_range: str | None = None


@dataclass(frozen=True)
class CandidateMatchInput:
    """Normalized read-only candidate snapshot assembled from stored DB data."""

    skills: list[str] = field(default_factory=list)
    headline: str | None = None
    summary: str | None = None
    location: str | None = None
    experience: list[CandidateExperienceInput] = field(default_factory=list)
    projects: list[str] = field(default_factory=list)
    education_texts: list[str] = field(default_factory=list)
    desired_roles: list[str] = field(default_factory=list)
    preferred_work_modes: list[WorkMode] = field(default_factory=list)
    preferred_locations: list[str] = field(default_factory=list)
    preferred_employment_types: list[EmploymentType] = field(default_factory=list)
    willing_to_relocate: bool | None = None
    explicit_full_time_years: float | None = None


@dataclass(frozen=True)
class JobMatchInput:
    """Normalized read-only job snapshot assembled from a Job row."""

    title: str
    company_name: str
    location: str | None = None
    work_mode: WorkMode = WorkMode.UNKNOWN
    employment_type: EmploymentType = EmploymentType.UNKNOWN
    description: str | None = None
    required_skills: list[str] = field(default_factory=list)
    preferred_skills: list[str] = field(default_factory=list)
    experience_min: int | None = None
    experience_max: int | None = None


@dataclass(frozen=True)
class MatchEvaluationResult:
    """Complete deterministic scoring output for one candidate-job pair."""

    overall_score: float | None
    match_category: MatchCategory
    completeness_score: float
    algorithm_version: str
    dimension_scores: dict[str, DimensionEvaluation]
    explanation: MatchExplanation


def _norm_text(value: str | None) -> str:
    if not value:
        return ""
    cleaned = unicodedata.normalize("NFKC", value).replace("\u00a0", " ")
    return _SPACE_RE.sub(" ", cleaned).strip()


def canonicalize_skill(raw: str) -> str:
    """Normalize whitespace/case and resolve curated conservative aliases."""
    key = _norm_text(raw).lower().strip(" .,-")
    return _ALIAS_TO_CANONICAL.get(key, key)


def _tokenize_keywords(text: str | None) -> set[str]:
    """Extract deduplicated lowercase content tokens (repeated words count once)."""
    cleaned = _norm_text(text).lower()
    if not cleaned:
        return set()
    return {
        tok.strip(".")
        for tok in _TOKEN_RE.findall(cleaned)
        if len(tok.strip(".")) >= 2 and tok.strip(".") not in _STOP_WORDS
    }


def _parse_single_month_year(token: str, *, end_of_year: bool = False) -> tuple[int, int] | None:
    cleaned = token.strip().lower().replace(".", "")
    if cleaned in {"present", "current", "now"}:
        now = datetime.now(timezone.utc)
        return (now.year, now.month)

    m_my = re.match(r"^([a-z]+)\s+(\d{4})$", cleaned)
    if m_my and m_my.group(1) in _MONTH_MAP:
        return (int(m_my.group(2)), _MONTH_MAP[m_my.group(1)])

    m_slash = re.match(r"^(\d{1,2})/(\d{4})$", cleaned)
    if m_slash:
        month, year = int(m_slash.group(1)), int(m_slash.group(2))
        if 1 <= month <= 12:
            return (year, month)

    m_year = re.match(r"^(\d{4})$", cleaned)
    if m_year:
        return (int(m_year.group(1)), 12 if end_of_year else 1)

    return None


def _estimate_full_time_years(
    experiences: list[CandidateExperienceInput],
    explicit_years: float | None,
) -> tuple[float | None, int]:
    """Estimate non-overlapping full-time experience years; skips intern/freelance roles."""
    if explicit_years is not None and explicit_years >= 0:
        return round(explicit_years, 2), 0

    intervals: list[tuple[int, int]] = []
    skipped_non_ft = 0

    for exp in experiences:
        title = exp.title or ""
        if _NON_FULL_TIME_ROLE_RE.search(title):
            skipped_non_ft += 1
            continue
        if not exp.date_range:
            continue
        parts = _RANGE_SPLIT_RE.split(exp.date_range.strip(), maxsplit=1)
        if len(parts) != 2:
            continue
        start = _parse_single_month_year(parts[0], end_of_year=False)
        end = _parse_single_month_year(parts[1], end_of_year=True)
        if start is None or end is None:
            continue
        start_idx = start[0] * 12 + start[1]
        end_idx = end[0] * 12 + end[1]
        if end_idx >= start_idx:
            intervals.append((start_idx, end_idx))

    if not intervals:
        return None, skipped_non_ft

    # Merge overlapping intervals so concurrent roles are not double-counted.
    intervals.sort()
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    total_months = sum(max(1, e - s) for s, e in merged)
    return round(total_months / 12.0, 2), skipped_non_ft


def _detect_degree_level(text: str | None) -> tuple[int, str] | None:
    if not text:
        return None
    for level, label, pattern in _DEGREE_PATTERNS:
        if pattern.search(text):
            return level, label
    return None


def _evaluate_skills(
    candidate: CandidateMatchInput,
    job: JobMatchInput,
    weight: float,
    positives: list[str],
    concerns: list[str],
    unknowns: list[str],
) -> tuple[DimensionEvaluation, list[str], list[str]]:
    if not job.required_skills:
        unknowns.append("Job does not list structured required skills.")
        return (
            DimensionEvaluation(
                status="unknown",
                score=None,
                weight=weight,
                assessment="No structured required skills provided by the job.",
            ),
            [],
            [],
        )

    if not candidate.skills:
        unknowns.append("Candidate profile has no recorded skills.")
        return (
            DimensionEvaluation(
                status="unknown",
                score=None,
                weight=weight,
                assessment="Candidate has no recorded skills to evaluate.",
            ),
            [],
            [],
        )

    cand_canonical = {canonicalize_skill(s) for s in candidate.skills if _norm_text(s)}
    matched: list[str] = []
    missing: list[str] = []
    seen_req: set[str] = set()

    for skill in job.required_skills:
        canon = canonicalize_skill(skill)
        if not canon or canon in seen_req:
            continue
        seen_req.add(canon)
        if canon in cand_canonical:
            matched.append(skill)
        else:
            missing.append(skill)

    total_req = len(matched) + len(missing)
    if total_req == 0:
        unknowns.append("Job required skills list contained no usable entries.")
        return (
            DimensionEvaluation(
                status="unknown",
                score=None,
                weight=weight,
                assessment="No usable required skills found.",
            ),
            [],
            [],
        )

    score = round(100.0 * len(matched) / total_req, 2)
    status = "matched" if score == 100.0 else "partial" if score > 0 else "mismatch"
    assessment = f"Matched {len(matched)} of {total_req} required skills ({score:.0f}%)."

    if matched:
        positives.append(f"Matches required skills: {', '.join(matched[:6])}.")
    if missing:
        concerns.append(f"Missing required skills: {', '.join(missing[:6])}.")

    return (
        DimensionEvaluation(
            status=status,
            score=score,
            weight=weight,
            assessment=assessment,
        ),
        matched,
        missing,
    )


def _evaluate_experience(
    candidate: CandidateMatchInput,
    job: JobMatchInput,
    weight: float,
    positives: list[str],
    concerns: list[str],
    unknowns: list[str],
) -> DimensionEvaluation:
    if job.experience_min is None and job.experience_max is None:
        unknowns.append("Job does not specify experience requirements.")
        return DimensionEvaluation(
            status="unknown",
            score=None,
            weight=weight,
            assessment="Job does not state minimum or maximum experience years.",
        )

    cand_years, skipped_non_ft = _estimate_full_time_years(
        candidate.experience,
        candidate.explicit_full_time_years,
    )
    if cand_years is None:
        note = "Candidate full-time experience years could not be determined."
        if skipped_non_ft > 0:
            note += (
                f" ({skipped_non_ft} internship/freelance role(s) were not "
                "automatically counted as full-time experience.)"
            )
        unknowns.append(note)
        return DimensionEvaluation(
            status="unknown",
            score=None,
            weight=weight,
            assessment=note,
        )

    min_req = job.experience_min
    max_req = job.experience_max

    if (min_req is None or cand_years >= min_req) and (
        max_req is None or cand_years <= max_req
    ):
        score = 100.0
        status = "matched"
        assessment = f"Estimated {cand_years:.1f} yrs fits required range."
        positives.append(assessment)
    elif min_req is not None and cand_years < min_req:
        score = round(100.0 * cand_years / min_req, 2) if min_req > 0 else 100.0
        status = "partial" if score >= 50.0 else "mismatch"
        assessment = (
            f"Estimated {cand_years:.1f} yrs is below requested minimum of {min_req} yrs."
        )
        concerns.append(assessment)
    else:
        assert max_req is not None
        excess = cand_years - max_req
        score = max(50.0, round(100.0 - min(50.0, excess * 10.0), 2))
        status = "partial"
        assessment = (
            f"Estimated {cand_years:.1f} yrs exceeds stated maximum of {max_req} yrs."
        )
        concerns.append(assessment)

    if skipped_non_ft > 0:
        assessment += (
            f" Excluded {skipped_non_ft} internship/freelance role(s) from full-time total."
        )

    return DimensionEvaluation(
        status=status,
        score=score,
        weight=weight,
        assessment=assessment,
    )


def _evaluate_relevance(
    candidate: CandidateMatchInput,
    job: JobMatchInput,
    weight: float,
    positives: list[str],
    concerns: list[str],
    unknowns: list[str],
) -> DimensionEvaluation:
    title_tokens = _tokenize_keywords(job.title)
    desc_tokens = _tokenize_keywords(job.description)
    if not title_tokens and not desc_tokens:
        unknowns.append("Insufficient title/description text for relevance.")
        return DimensionEvaluation(
            status="unknown",
            score=None,
            weight=weight,
            assessment="Insufficient title or description text to evaluate relevance.",
        )

    job_tokens = title_tokens | desc_tokens | {
        tok for s in job.required_skills for tok in _tokenize_keywords(s)
    }

    cand_parts: list[str] = []
    if candidate.headline:
        cand_parts.append(candidate.headline)
    if candidate.summary:
        cand_parts.append(candidate.summary)
    cand_parts.extend(candidate.desired_roles)
    cand_parts.extend(candidate.skills)
    for exp in candidate.experience:
        if exp.title:
            cand_parts.append(exp.title)

    cand_tokens = _tokenize_keywords(" ".join(cand_parts))

    if not job_tokens or not cand_tokens:
        unknowns.append("Insufficient title/description or profile text for relevance.")
        return DimensionEvaluation(
            status="unknown",
            score=None,
            weight=weight,
            assessment="Insufficient text data to evaluate title and role relevance.",
        )

    overall_overlap = min(1.0, len(job_tokens & cand_tokens) / min(len(job_tokens), 20))
    if title_tokens:
        title_overlap = len(title_tokens & cand_tokens) / len(title_tokens)
        score = round(100.0 * (0.6 * title_overlap + 0.4 * overall_overlap), 2)
        assessment = (
            f"Title keyword overlap {title_overlap * 100:.0f}%, "
            f"profile-to-job keyword overlap {overall_overlap * 100:.0f}%."
        )
    else:
        score = round(100.0 * overall_overlap, 2)
        assessment = (
            f"Title unavailable; profile-to-job keyword overlap {overall_overlap * 100:.0f}%."
        )
    status = "matched" if score >= 70.0 else "partial" if score >= 35.0 else "mismatch"
    if score >= 60.0:
        positives.append(f"Strong title/profile alignment with '{job.title}'.")
    elif score < 30.0:
        concerns.append(f"Low title/keyword alignment with '{job.title}'.")

    return DimensionEvaluation(
        status=status,
        score=score,
        weight=weight,
        assessment=assessment,
    )


def _locations_compatible(cand_loc: str, job_loc: str) -> bool:
    c_norm = _norm_text(cand_loc).lower()
    j_norm = _norm_text(job_loc).lower()
    if not c_norm or not j_norm:
        return False
    if _GLOBAL_REMOTE_GEO_RE.search(j_norm):
        return True
    if c_norm in j_norm or j_norm in c_norm:
        return True
    c_tokens = {t.strip(",") for t in c_norm.split() if len(t.strip(",")) >= 2}
    j_tokens = {t.strip(",") for t in j_norm.split() if len(t.strip(",")) >= 2}
    return bool(c_tokens & j_tokens)


def _evaluate_location_work_mode(
    candidate: CandidateMatchInput,
    job: JobMatchInput,
    weight: float,
    positives: list[str],
    concerns: list[str],
    unknowns: list[str],
) -> DimensionEvaluation:
    has_cand_pref = bool(
        candidate.preferred_work_modes
        or candidate.preferred_locations
        or candidate.location
    )
    has_job_info = bool(job.work_mode is not WorkMode.UNKNOWN or job.location)

    if not has_cand_pref or not has_job_info:
        unknowns.append("Location or work-mode preferences/requirements are incomplete.")
        return DimensionEvaluation(
            status="unknown",
            score=None,
            weight=weight,
            assessment="Missing candidate preferences or job location/work-mode data.",
        )

    cand_locations = candidate.preferred_locations or (
        [candidate.location] if candidate.location else []
    )

    # Check work-mode compatibility first when candidate stated explicit work-mode preferences.
    if candidate.preferred_work_modes and job.work_mode is not WorkMode.UNKNOWN:
        if job.work_mode not in candidate.preferred_work_modes:
            msg = (
                f"Job is {job.work_mode.value}, outside candidate preferred modes "
                f"({', '.join(m.value for m in candidate.preferred_work_modes)})."
            )
            concerns.append(msg)
            return DimensionEvaluation(
                status="mismatch",
                score=0.0,
                weight=weight,
                assessment=msg,
            )

    if job.work_mode is WorkMode.REMOTE:
        if not candidate.preferred_work_modes:
            # Never assume every remote job is suitable without explicit preference.
            unknowns.append("Candidate has not confirmed remote work-mode preference.")
            return DimensionEvaluation(
                status="unknown",
                score=None,
                weight=weight,
                assessment="Job is remote, but candidate work-mode preference is unspecified.",
            )
        if not job.location or _GLOBAL_REMOTE_GEO_RE.search(job.location):
            msg = "Remote work mode matches candidate preference."
            positives.append(msg)
            return DimensionEvaluation(
                status="matched",
                score=100.0,
                weight=weight,
                assessment=msg,
            )
        if cand_locations and any(
            _locations_compatible(cl, job.location) for cl in cand_locations
        ):
            msg = f"Remote region ({job.location}) aligns with candidate location."
            positives.append(msg)
            return DimensionEvaluation(
                status="matched",
                score=100.0,
                weight=weight,
                assessment=msg,
            )
        msg = f"Remote job appears restricted to '{job.location}'."
        concerns.append(msg)
        return DimensionEvaluation(
            status="mismatch",
            score=25.0,
            weight=weight,
            assessment=msg,
        )

    # Hybrid / Onsite / unknown-mode location comparison
    if not job.location or not cand_locations:
        unknowns.append("Cannot compare onsite/hybrid location without both locations.")
        return DimensionEvaluation(
            status="unknown",
            score=None,
            weight=weight,
            assessment="Missing location details for onsite/hybrid comparison.",
        )

    if any(_locations_compatible(cl, job.location) for cl in cand_locations):
        msg = f"Job location ({job.location}) matches candidate location/preference."
        positives.append(msg)
        return DimensionEvaluation(
            status="matched",
            score=100.0,
            weight=weight,
            assessment=msg,
        )

    if candidate.willing_to_relocate is True:
        msg = f"Location differs ({job.location}), but candidate indicated willingness to relocate."
        positives.append(msg)
        return DimensionEvaluation(
            status="partial",
            score=70.0,
            weight=weight,
            assessment=msg,
        )

    msg = f"Job location ({job.location}) differs from candidate location with no relocation preference."
    concerns.append(msg)
    return DimensionEvaluation(
        status="mismatch",
        score=20.0,
        weight=weight,
        assessment=msg,
    )


def _evaluate_education(
    candidate: CandidateMatchInput,
    job: JobMatchInput,
    weight: float,
    positives: list[str],
    concerns: list[str],
    unknowns: list[str],
) -> DimensionEvaluation:
    job_req = _detect_degree_level(job.description)
    if job_req is None:
        unknowns.append("Job description does not state a specific degree requirement.")
        return DimensionEvaluation(
            status="unknown",
            score=None,
            weight=weight,
            assessment="No explicit degree requirement found in job data.",
        )

    cand_degrees = [
        deg for text in candidate.education_texts if (deg := _detect_degree_level(text))
    ]
    if not cand_degrees:
        unknowns.append("Candidate profile has no parseable education level.")
        return DimensionEvaluation(
            status="unknown",
            score=None,
            weight=weight,
            assessment="Candidate education level is unavailable.",
        )

    req_level, req_label = job_req
    best_level, best_label = max(cand_degrees, key=lambda d: d[0])
    if best_level >= req_level:
        msg = f"Candidate {best_label} meets required {req_label} degree."
        positives.append(msg)
        return DimensionEvaluation(
            status="matched",
            score=100.0,
            weight=weight,
            assessment=msg,
        )

    gap = req_level - best_level
    score = 50.0 if gap == 1 else 20.0
    msg = f"Candidate {best_label} is below requested {req_label} degree."
    concerns.append(msg)
    return DimensionEvaluation(
        status="partial" if gap == 1 else "mismatch",
        score=score,
        weight=weight,
        assessment=msg,
    )


def _evaluate_employment_type(
    candidate: CandidateMatchInput,
    job: JobMatchInput,
    weight: float,
    positives: list[str],
    concerns: list[str],
    unknowns: list[str],
) -> DimensionEvaluation:
    if (
        job.employment_type is EmploymentType.UNKNOWN
        or not candidate.preferred_employment_types
    ):
        unknowns.append("Employment type or candidate preference is unavailable.")
        return DimensionEvaluation(
            status="unknown",
            score=None,
            weight=weight,
            assessment="Missing employment type or explicit candidate preference.",
        )

    if job.employment_type in candidate.preferred_employment_types:
        msg = f"Employment type '{job.employment_type.value}' matches candidate preference."
        positives.append(msg)
        return DimensionEvaluation(
            status="matched",
            score=100.0,
            weight=weight,
            assessment=msg,
        )

    msg = (
        f"Employment type '{job.employment_type.value}' does not match preferred "
        f"({', '.join(t.value for t in candidate.preferred_employment_types)})."
    )
    concerns.append(msg)
    return DimensionEvaluation(
        status="mismatch",
        score=0.0,
        weight=weight,
        assessment=msg,
    )


def _classify_score(
    score: float | None,
    config: MatchingConfig,
) -> MatchCategory:
    if score is None:
        return MatchCategory.INSUFFICIENT_DATA
    if score >= config.thresholds.strong_match:
        return MatchCategory.STRONG_MATCH
    if score >= config.thresholds.good_match:
        return MatchCategory.GOOD_MATCH
    if score >= config.thresholds.moderate_match:
        return MatchCategory.MODERATE_MATCH
    return MatchCategory.LOW_MATCH


def evaluate_candidate_job_match(
    candidate: CandidateMatchInput,
    job: JobMatchInput,
    *,
    config: MatchingConfig = DEFAULT_MATCHING_CONFIG,
) -> MatchEvaluationResult:
    """Deterministically score and explain compatibility between a candidate and job.

    Unknown dimensions are excluded from the denominator and remaining weights
    are proportionally normalized. Pure function: zero DB, network, or LLM access.
    """
    positives: list[str] = []
    concerns: list[str] = []
    unknowns: list[str] = []

    w = config.weights
    skills_dim, matched_skills, missing_skills = _evaluate_skills(
        candidate, job, w.skills, positives, concerns, unknowns
    )
    exp_dim = _evaluate_experience(
        candidate, job, w.experience, positives, concerns, unknowns
    )
    rel_dim = _evaluate_relevance(
        candidate, job, w.relevance, positives, concerns, unknowns
    )
    loc_dim = _evaluate_location_work_mode(
        candidate, job, w.location_work_mode, positives, concerns, unknowns
    )
    edu_dim = _evaluate_education(
        candidate, job, w.education, positives, concerns, unknowns
    )
    emp_dim = _evaluate_employment_type(
        candidate, job, w.employment_type, positives, concerns, unknowns
    )

    dims: dict[str, DimensionEvaluation] = {
        "skills": skills_dim,
        "experience": exp_dim,
        "relevance": rel_dim,
        "location_work_mode": loc_dim,
        "education": edu_dim,
        "employment_type": emp_dim,
    }

    active_weight = sum(d.weight for d in dims.values() if d.score is not None)
    total_weight = w.total

    if active_weight <= 0 or total_weight <= 0:
        overall_score: float | None = None
        completeness_score = 0.0
    else:
        weighted_sum = sum(
            (d.score or 0.0) * d.weight for d in dims.values() if d.score is not None
        )
        overall_score = round(weighted_sum / active_weight, 2)
        completeness_score = round(100.0 * active_weight / total_weight, 2)
        for key, dim in dims.items():
            if dim.score is not None:
                dims[key] = dim.model_copy(
                    update={
                        "normalized_weight": round(
                            100.0 * dim.weight / active_weight, 2
                        )
                    }
                )

    explanation = MatchExplanation(
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        experience_assessment=exp_dim.assessment,
        location_work_mode_assessment=loc_dim.assessment,
        education_assessment=edu_dim.assessment,
        employment_type_assessment=emp_dim.assessment,
        relevance_assessment=rel_dim.assessment,
        positive_reasons=positives,
        potential_concerns=concerns,
        unknown_information=unknowns,
    )

    return MatchEvaluationResult(
        overall_score=overall_score,
        match_category=_classify_score(overall_score, config),
        completeness_score=completeness_score,
        algorithm_version=config.algorithm_version,
        dimension_scores=dims,
        explanation=explanation,
    )
