from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.models.enums import WorkMode
from app.services.job_matching.engine import CandidateMatchInput, canonicalize_skill

_NON_FT_RE = re.compile(r"\b(?:intern|internship|freelance|student|apprentice)\b", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")

# Domain-role expansion heuristics (not a fixed synonym wall: combined with candidate text).
_SKILL_ROLE_HINTS: tuple[tuple[frozenset[str], tuple[str, ...]], ...] = (
    (frozenset({"django", "fastapi", "flask"}), ("Python Backend Developer", "Backend API Developer")),
    (frozenset({"python"}), ("Python Developer", "Python Software Engineer")),
    (frozenset({"flutter", "dart"}), ("Flutter Developer", "Cross-Platform Mobile Developer")),
    (frozenset({"react", "next.js", "vue.js", "angular"}), ("Frontend Developer", "Full Stack Developer")),
    (frozenset({"node.js", "typescript"}), ("Backend Engineer", "Full Stack Developer")),
    (frozenset({"postgresql", "sqlalchemy"}), ("Backend Software Engineer",)),
    (frozenset({"docker", "kubernetes"}), ("Backend DevOps Engineer",)),
)


@dataclass(frozen=True)
class SkillEvidenceClassification:
    """Distinguishes proven experience skills from project-only or unverified skills."""

    professional_skills: list[str] = field(default_factory=list)
    internship_or_freelance_skills: list[str] = field(default_factory=list)
    project_skills: list[str] = field(default_factory=list)
    unverified_skills: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PlannedSearchQuery:
    """One explainable search query derived from candidate evidence."""

    query_text: str
    keywords: str
    role_title: str | None
    location: str | None
    work_mode: WorkMode | None
    rationale: str
    priority: int = 1


@dataclass(frozen=True)
class CandidateSearchPlan:
    """Structured, auditable search strategy generated from a candidate profile."""

    queries: list[PlannedSearchQuery]
    skill_classification: SkillEvidenceClassification
    assumptions: list[str]
    experience_level: str


def _classify_skills(candidate: CandidateMatchInput) -> SkillEvidenceClassification:
    ft_blob = " ".join(
        e.title or "" for e in candidate.experience if not _NON_FT_RE.search(e.title or "")
    ).lower()
    non_ft_blob = " ".join(
        e.title or "" for e in candidate.experience if _NON_FT_RE.search(e.title or "")
    ).lower()
    proj_blob = " ".join(candidate.projects).lower()
    summary_blob = f"{candidate.headline or ''} {candidate.summary or ''}".lower()

    prof: list[str] = []
    intern: list[str] = []
    proj: list[str] = []
    unverified: list[str] = []
    seen: set[str] = set()

    for raw in candidate.skills:
        skill = _SPACE_RE.sub(" ", raw).strip()
        canon = canonicalize_skill(skill)
        if not canon or canon in seen:
            continue
        seen.add(canon)
        low = skill.lower()
        if low in ft_blob or (ft_blob and low in summary_blob):
            prof.append(skill)
        elif low in non_ft_blob:
            intern.append(skill)
        elif low in proj_blob:
            proj.append(skill)
        else:
            unverified.append(skill)

    return SkillEvidenceClassification(
        professional_skills=prof,
        internship_or_freelance_skills=intern,
        project_skills=proj,
        unverified_skills=unverified,
    )


def _infer_experience_level(candidate: CandidateMatchInput) -> tuple[str, str | None]:
    has_ft = any(not _NON_FT_RE.search(e.title or "") for e in candidate.experience if e.title)
    has_intern = any(_NON_FT_RE.search(e.title or "") for e in candidate.experience if e.title)
    if candidate.explicit_full_time_years is not None:
        if candidate.explicit_full_time_years >= 5:
            return ("senior", None)
        if candidate.explicit_full_time_years >= 2:
            return ("mid", None)
        return ("junior", None)
    if has_ft:
        return ("mid_or_junior", "No explicit total years provided; kept search open across junior/mid roles.")
    if has_intern:
        return ("entry_level", "Only internship/freelance history detected; included junior/entry-level search variants.")
    return ("unspecified", "No structured work history found; defaulted to broad engineering queries.")


def build_search_plan(
    candidate: CandidateMatchInput,
    *,
    previous_queries: set[str] | None = None,
    max_queries: int = 6,
) -> CandidateSearchPlan:
    """Derive explainable, diversified search queries without calling an LLM."""
    prev_norm = {q.strip().lower() for q in (previous_queries or set()) if q.strip()}
    assumptions: list[str] = []
    skill_cls = _classify_skills(candidate)
    exp_level, exp_note = _infer_experience_level(candidate)
    if exp_note:
        assumptions.append(exp_note)

    preferred_location = (
        candidate.preferred_locations[0]
        if candidate.preferred_locations
        else candidate.location
    )
    if not candidate.preferred_locations:
        if candidate.location:
            assumptions.append(
                f"No explicit preferred_locations approved; used profile location '{candidate.location}' as soft query hint."
            )
        else:
            assumptions.append("No location preference configured; left location unconstrained.")

    preferred_mode: WorkMode | None = (
        candidate.preferred_work_modes[0] if candidate.preferred_work_modes else None
    )
    if preferred_mode is None:
        assumptions.append(
            "No explicit work_mode preference approved; did not restrict search to remote-only."
        )

    candidates: list[PlannedSearchQuery] = []
    seen_q: set[str] = set()

    def _add(role: str, keywords: str, rationale: str, priority: int, *, use_loc: bool = False) -> None:
        loc = preferred_location if use_loc else None
        q_text = f"{role} {loc}".strip() if loc else role
        norm = q_text.lower()
        if norm in seen_q:
            return
        seen_q.add(norm)
        # Deprioritize queries already run recently so subsequent discovery diversifies.
        eff_priority = priority + (10 if norm in prev_norm else 0)
        candidates.append(
            PlannedSearchQuery(
                query_text=q_text,
                keywords=keywords,
                role_title=role,
                location=loc,
                work_mode=preferred_mode,
                rationale=rationale,
                priority=eff_priority,
            )
        )

    # 1. Explicit approved desired roles
    for role in candidate.desired_roles[:3]:
        clean = _SPACE_RE.sub(" ", role).strip()
        if clean:
            _add(clean, clean.split()[0].lower(), "Explicit approved desired_role preference.", 1, use_loc=bool(preferred_location))

    # 2. Candidate headline
    if candidate.headline and candidate.headline.strip():
        clean_hl = _SPACE_RE.sub(" ", candidate.headline).strip()
        first_kw = next((w for w in clean_hl.lower().split() if len(w) >= 3 and w not in {"senior", "junior", "lead"}), "software")
        _add(clean_hl, first_kw, "Derived from candidate headline.", 2)

    # 3. Evidence-backed skills (professional + project + internship before unverified)
    ordered_skills = (
        skill_cls.professional_skills
        + skill_cls.internship_or_freelance_skills
        + skill_cls.project_skills
        + skill_cls.unverified_skills
    )
    canon_skills = {canonicalize_skill(s) for s in ordered_skills}

    for skill_group, role_hints in _SKILL_ROLE_HINTS:
        overlap = sorted(skill_group & canon_skills)
        if not overlap:
            continue
        is_verified = any(
            canonicalize_skill(s) in overlap
            for s in (
                skill_cls.professional_skills
                + skill_cls.internship_or_freelance_skills
                + skill_cls.project_skills
            )
        )
        ev_label = "evidence-backed" if is_verified else "listed skill (no supporting experience/project text)"
        for role_hint in role_hints:
            prefix = "Junior " if exp_level == "entry_level" and "Junior" not in role_hint else ""
            title = f"{prefix}{role_hint}"
            _add(
                title,
                overlap[0],
                f"Inferred from {ev_label}: {', '.join(overlap)}.",
                3 if is_verified else 5,
                use_loc=(preferred_mode is not WorkMode.REMOTE and bool(preferred_location)),
            )

    # 4. Safe fallback if resume/profile had minimal extractable terms
    if not candidates:
        assumptions.append("Insufficient resume skills/roles; defaulted to general Software Engineer query.")
        _add("Software Engineer", "software", "Conservative fallback query.", 6)

    candidates.sort(key=lambda q: (q.priority, q.query_text.lower()))
    return CandidateSearchPlan(
        queries=candidates[:max_queries],
        skill_classification=skill_cls,
        assumptions=assumptions,
        experience_level=exp_level,
    )
