from __future__ import annotations

import re

from app.schemas.profile import (
    CandidateProfileExtraction,
    CertificationEntry,
    EducationEntry,
    ExperienceEntry,
    ExtractedField,
    ProjectEntry,
)
from app.services.resume_extraction import DocumentEmptyError

# Canonical section names -> accepted heading aliases (lowercased).
_SECTION_ALIASES: dict[str, set[str]] = {
    "summary": {
        "summary",
        "professional summary",
        "executive summary",
        "profile",
        "professional profile",
        "about",
        "about me",
        "objective",
        "career objective",
    },
    "skills": {
        "skills",
        "technical skills",
        "core skills",
        "skills & technologies",
        "skills and technologies",
        "technologies",
        "tech stack",
        "tools & technologies",
        "tools and technologies",
        "competencies",
        "core competencies",
        "programming languages",
    },
    "experience": {
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "employment history",
        "career history",
        "relevant experience",
        "work history",
    },
    "education": {
        "education",
        "academic background",
        "academics",
        "academic qualifications",
        "qualifications",
        "education & training",
    },
    "projects": {
        "projects",
        "selected projects",
        "personal projects",
        "key projects",
        "technical projects",
        "academic projects",
        "open source",
    },
    "certifications": {
        "certifications",
        "certificates",
        "licenses & certifications",
        "certifications & licenses",
        "licenses and certifications",
        "professional certifications",
        "credentials",
    },
}

_ALIAS_TO_SECTION: dict[str, str] = {
    alias: section for section, aliases in _SECTION_ALIASES.items() for alias in aliases
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\w)"
)
_URL_RE = re.compile(r"(?:https?://|www\.|linkedin\.com|github\.com)\S+", re.IGNORECASE)

_MONTH_NAME = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DATE_TOKEN = rf"(?:{_MONTH_NAME}\.?\s+\d{{4}}|\d{{2}}/\d{{4}}|\d{{4}})"
_DATE_RANGE_RE = re.compile(
    rf"\b({_DATE_TOKEN}\s*(?:-|–|—|\bto\b)\s*(?:present|current|now|{_DATE_TOKEN}))\b",
    re.IGNORECASE,
)
_SINGLE_DATE_RE = re.compile(rf"\b({_DATE_TOKEN})\b", re.IGNORECASE)

_LOCATION_RE = re.compile(
    r"^(?:[Rr][Ee][Mm][Oo][Tt][Ee]|[A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,2},\s*(?:[A-Z]{2}|[A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+)?)(?:\s+\d{5}(?:-\d{4})?)?)$"
)

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+•·▪◦‣∙●\uf0b7\uf0a7\uf0d8])\s+")
_HEADING_DECORATION_RE = re.compile(r"^[\s#=*_-]+|[\s#=*_:-]+$")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")

_ROLE_KEYWORDS = (
    "engineer",
    "developer",
    "architect",
    "manager",
    "lead",
    "analyst",
    "scientist",
    "designer",
    "consultant",
    "specialist",
    "director",
    "intern",
    "administrator",
    "programmer",
    "researcher",
    "sre",
    "devops",
)
_NON_NAME_WORDS = {
    *_ROLE_KEYWORDS,
    "resume",
    "cv",
    "curriculum",
    "vitae",
    "summary",
    "profile",
    "remote",
    "software",
    "senior",
    "junior",
    "staff",
    "principal",
    "backend",
    "frontend",
    "fullstack",
    "full-stack",
    "data",
    "machine",
    "learning",
}
_DEGREE_RE = re.compile(
    r"\b(?:ph\.?d\.?|m\.?b\.?a\.?|m\.?s\.?c?\.?|m\.?tech\.?|m\.?e\.?|m\.?a\.?|"
    r"b\.?s\.?c?\.?|b\.?tech\.?|b\.?e\.?|b\.?a\.?|bachelor(?:'s)?|master(?:'s)?|"
    r"doctor(?:ate)?|associate(?:'s)?|diploma)\b",
    re.IGNORECASE,
)
_INSTITUTION_RE = re.compile(
    r"\b(?:university|college|institute|school|academy|polytechnic)\b",
    re.IGNORECASE,
)
_TECH_PREFIX_RE = re.compile(
    r"^(?:tech(?:nologies)?|stack|tools|built with)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_PAIR_SPLIT_RE = re.compile(r"\s*(?:\||–|—|\s-\s)\s*")


def _is_bullet_line(line: str) -> bool:
    return bool(_BULLET_PREFIX_RE.match(line))


def _strip_bullet(line: str) -> str:
    return _BULLET_PREFIX_RE.sub("", line, count=1).strip()


def _normalize_heading_candidate(line: str) -> str:
    return re.sub(r"\s+", " ", _HEADING_DECORATION_RE.sub("", line)).strip().lower()


def _is_unknown_standalone_heading(line: str) -> bool:
    """Detect short ALL-CAPS headings so unrelated sections don't bleed in."""
    stripped = _HEADING_DECORATION_RE.sub("", line).strip()
    if not stripped or len(stripped) > 40 or _is_bullet_line(line):
        return False
    if any(ch.isdigit() for ch in stripped) or "@" in stripped or "," in stripped:
        return False
    words = stripped.split()
    return (
        1 <= len(words) <= 4
        and stripped.isupper()
        and all(any(ch.isalpha() for ch in w) for w in words)
    )


def _split_sections(text: str) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """Split resume text into header, canonical sections, and unmapped headings."""
    sections: dict[str, list[str]] = {"header": []}
    detected: list[str] = []
    unmapped: list[str] = []
    current_key = "header"

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            # Preserve blank lines as block separators inside sections.
            if sections.get(current_key) and sections[current_key][-1] != "":
                sections[current_key].append("")
            continue

        candidate = _normalize_heading_candidate(line)
        canonical = _ALIAS_TO_SECTION.get(candidate)

        if canonical is not None and len(line) <= 60 and not _is_bullet_line(line):
            current_key = canonical
            if canonical not in detected:
                detected.append(canonical)
            sections.setdefault(canonical, [])
            if sections[canonical] and sections[canonical][-1] != "":
                sections[canonical].append("")
            continue

        if current_key != "header" and _is_unknown_standalone_heading(line):
            unmapped_name = candidate
            if unmapped_name and unmapped_name not in unmapped:
                unmapped.append(unmapped_name)
            current_key = f"__unmapped__{unmapped_name}"
            sections.setdefault(current_key, [])
            continue

        sections.setdefault(current_key, []).append(line)

    # Trim trailing blank separator lines in each section.
    for key, lines in sections.items():
        while lines and lines[-1] == "":
            lines.pop()

    return sections, detected, unmapped


def _split_blocks(lines: list[str]) -> list[list[str]]:
    """Split section lines into contiguous non-empty blocks."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if not line:
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return blocks


def _extract_email(
    header_text: str,
    full_text: str,
    warnings: list[str],
) -> ExtractedField | None:
    header_matches = _EMAIL_RE.findall(header_text)
    source_section = "header" if header_matches else "document"
    raw_matches = header_matches or _EMAIL_RE.findall(full_text)

    unique: list[str] = []
    seen_lower: set[str] = set()
    for match in raw_matches:
        key = match.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            unique.append(match)

    if not unique:
        return None

    certainty = "high" if len(unique) == 1 else "low"
    if len(unique) > 1:
        warnings.append("Multiple email addresses detected; review recommended.")

    return ExtractedField(
        value=unique[0],
        certainty=certainty,
        source_section=source_section,
        source_text=unique[0],
    )


def _extract_phone(
    header_text: str,
    full_text: str,
    warnings: list[str],
) -> ExtractedField | None:
    def _find_phones(text: str) -> list[str]:
        found: list[str] = []
        seen_digits: set[str] = set()
        for match in _PHONE_RE.finditer(text):
            raw = match.group(0).strip()
            digits = re.sub(r"\D", "", raw)
            if not (10 <= len(digits) <= 15):
                continue
            if digits not in seen_digits:
                seen_digits.add(digits)
                found.append(raw)
        return found

    header_matches = _find_phones(header_text)
    source_section = "header" if header_matches else "document"
    unique = header_matches or _find_phones(full_text)

    if not unique:
        return None

    certainty = "high" if len(unique) == 1 else "low"
    if len(unique) > 1:
        warnings.append("Multiple phone numbers detected; review recommended.")

    return ExtractedField(
        value=unique[0],
        certainty=certainty,
        source_section=source_section,
        source_text=unique[0],
    )


def _looks_like_name(segment: str) -> bool:
    tokens = segment.split()
    if not (2 <= len(tokens) <= 4):
        return False
    if any(ch.isdigit() for ch in segment) or "@" in segment or "," in segment:
        return False
    if _URL_RE.search(segment):
        return False
    for token in tokens:
        clean = token.strip(".-'")
        if not clean or not all(ch.isalpha() or ch in "-'" for ch in token.rstrip(".")):
            return False
        if clean.lower() in _NON_NAME_WORDS:
            return False
    return True


def _extract_name_headline_location(
    header_lines: list[str],
    warnings: list[str],
) -> tuple[ExtractedField | None, ExtractedField | None, ExtractedField | None]:
    non_empty = [line for line in header_lines if line]
    if not non_empty:
        return None, None, None

    full_name: ExtractedField | None = None
    name_line_idx: int | None = None
    name_candidates: list[tuple[int, str, str]] = []

    for idx, line in enumerate(non_empty[:4]):
        segments = [seg.strip() for seg in line.split("|") if seg.strip()]
        for seg in segments:
            if _looks_like_name(seg):
                name_candidates.append((idx, seg, line))
                break

    if len(name_candidates) == 1:
        name_line_idx, name_value, name_source = name_candidates[0]
        certainty = "high" if name_line_idx == 0 else "medium"
        full_name = ExtractedField(
            value=name_value,
            certainty=certainty,
            source_section="header",
            source_text=name_source,
        )
    elif len(name_candidates) > 1:
        warnings.append("Multiple possible full name lines detected; left unset.")

    location: ExtractedField | None = None
    for line in non_empty:
        for seg in (s.strip() for s in line.split("|")):
            if not seg or _EMAIL_RE.search(seg) or _URL_RE.search(seg):
                continue
            if _LOCATION_RE.match(seg) and not (full_name and seg == full_name.value):
                certainty = "medium" if "," in seg else "low"
                location = ExtractedField(
                    value=seg,
                    certainty=certainty,
                    source_section="header",
                    source_text=line,
                )
                break
        if location is not None:
            break

    headline: ExtractedField | None = None
    if name_line_idx is not None and name_line_idx + 1 < len(non_empty):
        candidate_line = non_empty[name_line_idx + 1]
        if (
            len(candidate_line) <= 100
            and not _EMAIL_RE.search(candidate_line)
            and not _URL_RE.search(candidate_line)
            and not _PHONE_RE.search(candidate_line)
            and not _is_bullet_line(candidate_line)
            and not (location and candidate_line == location.value)
            and "|" not in candidate_line
        ):
            lower_line = candidate_line.lower()
            has_role_signal = any(kw in lower_line for kw in _ROLE_KEYWORDS)
            headline = ExtractedField(
                value=candidate_line,
                certainty="medium" if has_role_signal else "low",
                source_section="header",
                source_text=candidate_line,
            )

    return full_name, headline, location


def _extract_summary(lines: list[str]) -> ExtractedField | None:
    non_empty = [line for line in lines if line]
    if not non_empty:
        return None
    joined = "\n".join(line if line else "" for line in lines).strip()
    joined = re.sub(r"\n{2,}", "\n\n", joined)
    return ExtractedField(
        value=joined,
        certainty="high",
        source_section="summary",
        source_text=joined,
    )


def _extract_skills(lines: list[str]) -> tuple[list[str], str | None]:
    non_empty = [line for line in lines if line]
    if not non_empty:
        return [], None

    skills: list[str] = []
    seen_lower: set[str] = set()

    for line in non_empty:
        body = _strip_bullet(line) if _is_bullet_line(line) else line
        # Strip optional category label like "Languages: Python, SQL".
        if ":" in body:
            _, _, remainder = body.partition(":")
            body = remainder.strip()

        parts = re.split(r"[,;|]", body)
        for part in parts:
            skill = re.sub(r"\s+", " ", part).strip(" .•·-")
            if not skill or len(skill) > 60:
                continue
            key = skill.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                skills.append(skill)

    return skills, "\n".join(non_empty)


def _extract_date_range(text: str) -> tuple[str | None, str]:
    match = _DATE_RANGE_RE.search(text)
    if not match:
        return None, text
    date_range = re.sub(r"\s+", " ", match.group(1)).strip()
    cleaned = (text[: match.start()] + " " + text[match.end() :]).strip(" |,-–—()")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return date_range, cleaned


def _group_entries_conservatively(
    lines: list[str],
    is_new_entry_header,
) -> list[list[str]]:
    """Group entries using blank lines first, falling back to header transitions."""
    blocks = _split_blocks(lines)
    entries: list[list[str]] = []

    for block in blocks:
        current: list[str] = []
        for line in block:
            if current and is_new_entry_header(line, current):
                entries.append(current)
                current = [line]
            else:
                current.append(line)
        if current:
            entries.append(current)

    return entries


def _extract_education(lines: list[str]) -> list[EducationEntry]:
    def _is_new_edu(line: str, current: list[str]) -> bool:
        if _is_bullet_line(line):
            return False
        if _is_bullet_line(current[-1]):
            return True
        if _DEGREE_RE.search(line) and any(_DEGREE_RE.search(c) for c in current):
            return True
        return False

    entries: list[EducationEntry] = []
    for block in _group_entries_conservatively(lines, _is_new_edu):
        source_text = "\n".join(block)
        degree: str | None = None
        institution: str | None = None
        date_range: str | None = None
        details: list[str] = []

        for raw_line in block:
            if _is_bullet_line(raw_line):
                details.append(_strip_bullet(raw_line))
                continue

            found_date, remainder = _extract_date_range(raw_line)
            if found_date and date_range is None:
                date_range = found_date
            elif date_range is None:
                single = _SINGLE_DATE_RE.search(raw_line)
                if single and (_DEGREE_RE.search(raw_line) or _INSTITUTION_RE.search(raw_line) or raw_line.strip() == single.group(1)):
                    date_range = single.group(1)
                    remainder = (
                        raw_line[: single.start()] + " " + raw_line[single.end() :]
                    ).strip(" |,-–—()")

            segments = [s.strip() for s in _PAIR_SPLIT_RE.split(remainder) if s.strip()]
            for seg in segments:
                if degree is None and _DEGREE_RE.search(seg):
                    degree = seg
                elif institution is None and _INSTITUTION_RE.search(seg):
                    institution = seg
                else:
                    details.append(seg)

        entries.append(
            EducationEntry(
                institution=institution,
                degree=degree,
                date_range=date_range,
                details=details,
                source_text=source_text,
            )
        )

    return entries


def _has_role_keyword(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in _ROLE_KEYWORDS)


def _extract_experience(lines: list[str]) -> list[ExperienceEntry]:
    def _is_new_exp(line: str, current: list[str]) -> bool:
        if _is_bullet_line(line):
            return False
        if _is_bullet_line(current[-1]):
            return True
        if _DATE_RANGE_RE.search(line) and any(_DATE_RANGE_RE.search(c) for c in current):
            return True
        return False

    entries: list[ExperienceEntry] = []
    for block in _group_entries_conservatively(lines, _is_new_exp):
        source_text = "\n".join(block)
        header_lines: list[str] = []
        highlights: list[str] = []

        for line in block:
            if _is_bullet_line(line):
                highlights.append(_strip_bullet(line))
            elif not highlights:
                header_lines.append(line)
            else:
                highlights.append(line)

        title: str | None = None
        company: str | None = None
        location: str | None = None
        date_range: str | None = None

        for h_line in header_lines:
            found_date, remainder = _extract_date_range(h_line)
            if found_date and date_range is None:
                date_range = found_date
            if not remainder:
                continue

            if " at " in remainder.lower() and title is None and company is None:
                parts = re.split(r"\s+at\s+", remainder, maxsplit=1, flags=re.IGNORECASE)
                if len(parts) == 2 and all(p.strip() for p in parts):
                    title = parts[0].strip()
                    company = parts[1].strip()
                    continue

            segments = [s.strip() for s in _PAIR_SPLIT_RE.split(remainder) if s.strip()]
            for seg in segments:
                if location is None and _LOCATION_RE.match(seg):
                    location = seg
                elif title is None and _has_role_keyword(seg):
                    title = seg
                elif company is None and seg != title:
                    company = seg
                elif title is None:
                    title = seg

        entries.append(
            ExperienceEntry(
                title=title,
                company=company,
                location=location,
                date_range=date_range,
                highlights=highlights,
                source_text=source_text,
            )
        )

    return entries


def _extract_projects(lines: list[str]) -> list[ProjectEntry]:
    def _is_new_project(line: str, current: list[str]) -> bool:
        if _is_bullet_line(line):
            return False
        if _TECH_PREFIX_RE.match(line):
            return False
        return _is_bullet_line(current[-1])

    entries: list[ProjectEntry] = []
    for block in _group_entries_conservatively(lines, _is_new_project):
        source_text = "\n".join(block)
        header = block[0]
        date_range, remainder = _extract_date_range(header)
        name: str | None = None
        technologies: list[str] = []
        highlights: list[str] = []

        if not _is_bullet_line(header):
            segments = [s.strip() for s in _PAIR_SPLIT_RE.split(remainder) if s.strip()]
            if segments:
                name = segments[0]
            if len(segments) > 1 and "," in segments[1]:
                technologies.extend(
                    t.strip() for t in segments[1].split(",") if t.strip()
                )
            elif len(segments) > 1:
                highlights.append(segments[1])
            body_lines = block[1:]
        else:
            body_lines = block

        for line in body_lines:
            cleaned = _strip_bullet(line) if _is_bullet_line(line) else line
            tech_match = _TECH_PREFIX_RE.match(cleaned)
            if tech_match:
                for item in re.split(r"[,;|]", tech_match.group(1)):
                    tech = item.strip()
                    if tech and tech not in technologies:
                        technologies.append(tech)
            elif cleaned:
                highlights.append(cleaned)

        entries.append(
            ProjectEntry(
                name=name,
                date_range=date_range,
                technologies=technologies,
                highlights=highlights,
                source_text=source_text,
            )
        )

    return entries


def _extract_certifications(lines: list[str]) -> list[CertificationEntry]:
    entries: list[CertificationEntry] = []
    for raw_line in lines:
        if not raw_line:
            continue
        cleaned = _strip_bullet(raw_line) if _is_bullet_line(raw_line) else raw_line
        if not cleaned:
            continue

        date_value: str | None = None
        remainder = cleaned
        date_match = _SINGLE_DATE_RE.search(cleaned)
        if date_match:
            date_value = date_match.group(1)
            remainder = (
                cleaned[: date_match.start()] + " " + cleaned[date_match.end() :]
            ).strip(" |,-–—()")
            remainder = re.sub(r"\s+", " ", remainder).strip()

        segments = [s.strip() for s in _PAIR_SPLIT_RE.split(remainder) if s.strip()]
        if not segments:
            continue

        name = segments[0]
        issuer = segments[1] if len(segments) > 1 else None
        entries.append(
            CertificationEntry(
                name=name,
                issuer=issuer,
                date=date_value,
                source_text=raw_line,
            )
        )

    return entries


def extract_candidate_profile(raw_text: str | None) -> CandidateProfileExtraction:
    """Conservatively parse extracted resume text into a structured profile.

    Pure deterministic function: never performs DB/network I/O, never logs PII
    or resume content, and leaves uncertain or missing fields unset.
    """
    if not raw_text:
        raise DocumentEmptyError(
            "Resume text must be extracted before extracting a candidate profile."
        )

    cleaned_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_text = cleaned_text.replace("\u00a0", " ")
    cleaned_text = _ZERO_WIDTH_RE.sub("", cleaned_text).strip()

    if not cleaned_text:
        raise DocumentEmptyError(
            "Resume text must be extracted before extracting a candidate profile."
        )

    sections, detected_sections, unmapped_sections = _split_sections(cleaned_text)
    warnings: list[str] = []

    header_lines = sections.get("header", [])
    header_text = "\n".join(line for line in header_lines if line)

    full_name, headline, location = _extract_name_headline_location(
        header_lines,
        warnings,
    )
    email = _extract_email(header_text, cleaned_text, warnings)
    phone = _extract_phone(header_text, cleaned_text, warnings)
    summary = _extract_summary(sections.get("summary", []))
    skills, skills_source_text = _extract_skills(sections.get("skills", []))
    education = _extract_education(sections.get("education", []))
    experience = _extract_experience(sections.get("experience", []))
    projects = _extract_projects(sections.get("projects", []))
    certifications = _extract_certifications(sections.get("certifications", []))

    return CandidateProfileExtraction(
        full_name=full_name,
        email=email,
        phone=phone,
        location=location,
        headline=headline,
        summary=summary,
        skills=skills,
        skills_source_text=skills_source_text,
        education=education,
        experience=experience,
        projects=projects,
        certifications=certifications,
        detected_sections=detected_sections,
        unmapped_sections=unmapped_sections,
        warnings=warnings,
    )
