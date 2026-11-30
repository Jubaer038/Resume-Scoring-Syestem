"""Deterministic resume-to-job-description scoring."""

from __future__ import annotations

import re
from collections.abc import Iterable

from .safety import filter_instruction_lines


SKILLS = (
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "sql", "nosql", "html", "css", "react", "angular", "vue", "node.js",
    "fastapi", "django", "flask", "spring", ".net", "rest api", "graphql",
    "microservices", "aws", "azure", "gcp", "docker", "kubernetes", "terraform",
    "linux", "git", "ci/cd", "jenkins", "github actions", "machine learning",
    "deep learning", "natural language processing", "nlp", "pandas", "numpy",
    "scikit-learn", "pytorch", "tensorflow", "llm", "rag", "data analysis",
    "data visualization", "power bi", "tableau", "excel", "statistics", "spark",
    "airflow", "dbt", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "project management", "agile", "scrum", "kanban", "leadership", "communication",
    "salesforce", " HubSpot", "seo", "sem", "content marketing", "figma", "ux design",
    "ui design", "user research", "product strategy", "accounting", "financial modeling",
    "budgeting", "risk management", "cybersecurity", "penetration testing", "siem",
    "nursing", "patient care", "clinical documentation", "customer service",
)

SECTION_PATTERNS = {
    "summary": r"\b(summary|profile|objective)\b",
    "experience": r"\b(experience|employment|work history|professional history)\b",
    "skills": r"\b(skills|technical skills|core competencies)\b",
    "projects": r"\b(projects|selected projects|portfolio)\b",
    "education": r"\b(education|academic background)\b",
    "certifications": r"\b(certifications|licenses|credentials)\b",
}

STOP_WORDS = set(
    "a an and are as at be by for from has have in into is it its of on or our that the "
    "their this to with will you your we candidate role required preferred strong ability "
    "work working years year experience skills responsibilities qualifications including "
    "using use must should team successful proven based plus equivalent knowledge support"
    .split()
)

ROLE_PATTERNS = (
    ("software engineer", ("software engineer", "software developer", "application developer")),
    ("ai developer", ("ai developer", "artificial intelligence developer")),
    ("machine learning engineer", ("machine learning engineer", "ml engineer")),
    ("data scientist", ("data scientist", "machine learning scientist")),
    ("data analyst", ("data analyst", "business intelligence analyst")),
    ("project manager", ("project manager", "program manager")),
    ("product manager", ("product manager",)),
    ("frontend developer", ("frontend developer", "front-end developer", "front end developer")),
    ("backend developer", ("backend developer", "back-end developer", "back end developer")),
    ("devops engineer", ("devops engineer", "site reliability engineer", "sre")),
    ("ux designer", ("ux designer", "user experience designer", "product designer")),
    ("marketing manager", ("marketing manager", "digital marketer")),
    ("accountant", ("accountant", "accounting specialist")),
    ("sales representative", ("sales representative", "account executive")),
    ("nurse", ("registered nurse", "nurse", "nursing")),
    ("cybersecurity analyst", ("cybersecurity analyst", "security analyst")),
)


def _tokens(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z][a-z0-9+#./-]*", text.lower())
        if token not in STOP_WORDS and len(token) > 1
    }


def _contains_phrase(text: str, phrase: str) -> bool:
    escaped = re.escape(phrase.strip().lower())
    return bool(re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text.lower()))


def extract_skills(text: str) -> list[str]:
    return sorted({skill.strip() for skill in SKILLS if _contains_phrase(text, skill)})


def _section_text(text: str, heading_pattern: str) -> str:
    lines = text.splitlines()
    found = False
    selected: list[str] = []
    heading = re.compile(heading_pattern, re.IGNORECASE)
    any_heading = re.compile("|".join(SECTION_PATTERNS.values()), re.IGNORECASE)
    for line in lines:
        if heading.search(line):
            found = True
            continue
        if found and any_heading.search(line) and len(line.strip()) < 80:
            break
        if found:
            selected.append(line)
    return "\n".join(selected) if found else text


def _percent(numerator: int, denominator: int, empty_value: int = 0) -> int:
    return round(100 * numerator / denominator) if denominator else empty_value


def _find_role(text: str) -> str | None:
    lowered = text.lower()
    for role, phrases in ROLE_PATTERNS:
        if any(_contains_phrase(lowered, phrase) for phrase in phrases):
            return role
    return None


def _experience_score(resume: str, jd: str) -> int:
    experience = _section_text(resume, SECTION_PATTERNS["experience"])
    jd_terms = _tokens(jd)
    resume_terms = _tokens(experience)
    relevance = _percent(len(jd_terms & resume_terms), len(jd_terms), 0)
    years_match = re.search(r"\b(\d{1,2})\s*\+?\s*years?\b", jd, re.IGNORECASE)
    if years_match:
        requested = int(years_match.group(1))
        candidate_years = [int(value) for value in re.findall(r"\b(\d{1,2})\s*\+?\s*years?\b", experience, re.IGNORECASE)]
        if candidate_years:
            relevance = round((relevance + min(100, 100 * max(candidate_years) / requested)) / 2)
    return relevance


def _project_score(resume: str, jd_terms: set[str], jd_skills: set[str]) -> int:
    projects = _section_text(resume, SECTION_PATTERNS["projects"])
    project_terms = _tokens(projects)
    term_score = _percent(len(project_terms & jd_terms), len(jd_terms), 0)
    project_skills = set(extract_skills(projects))
    skill_score = _percent(len(project_skills & jd_skills), len(jd_skills), 0)
    has_section = bool(re.search(SECTION_PATTERNS["projects"], resume, re.IGNORECASE))
    return round(term_score * 0.6 + skill_score * 0.3 + (10 if has_section else 0))


def _structure_score(resume: str) -> int:
    found = sum(bool(re.search(pattern, resume, re.IGNORECASE)) for pattern in SECTION_PATTERNS.values())
    has_email = bool(re.search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", resume))
    has_phone = bool(re.search(r"(?:\+?\d[\d ()-]{7,}\d)", resume))
    return min(100, round(found / len(SECTION_PATTERNS) * 80 + (10 if has_email else 0) + (10 if has_phone else 0)))


def _role_mismatch(resume: str, jd: str, alignment: int) -> tuple[bool, str | None]:
    target_role = _find_role(jd)
    if alignment < 4:
        return True, target_role
    resume_role = _find_role(resume)
    if target_role and resume_role and target_role != resume_role and alignment < 12:
        return True, target_role
    return False, target_role


def _suggestions(
    matched: Iterable[str], missing: list[str], breakdown: dict[str, int], mismatch: bool,
) -> list[str]:
    suggestions: list[str] = []
    if missing:
        suggestions.append("Add evidence for these JD skills only where accurate: " + ", ".join(missing[:8]) + ".")
    if breakdown["relevant_experience"] < 60:
        suggestions.append("Rewrite the most relevant work bullets to mirror the JD's responsibilities and quantify outcomes.")
    if breakdown["project_alignment"] < 50:
        suggestions.append("Add one or two projects that demonstrate the role's required skills, tools, and measurable results.")
    if breakdown["resume_structure"] < 70:
        suggestions.append("Use clear Summary, Experience, Skills, Projects, and Education headings; include contact details.")
    if mismatch:
        suggestions.append("The resume appears weakly aligned with the target role; foreground directly relevant experience and projects.")
    if not suggestions:
        suggestions.append("Keep the strongest role-specific evidence near the top and tailor each bullet to measurable JD outcomes.")
    return suggestions


def score_resume(resume_text: str, jd_text: str) -> dict:
    """Return a stable score and explainable findings; no LLM output affects scoring."""
    resume = filter_instruction_lines(resume_text or "").strip()
    jd = filter_instruction_lines(jd_text or "").strip()
    if len(resume) < 30:
        raise ValueError("Resume content is empty or too short to evaluate. Provide at least 30 characters of readable text.")
    if len(jd) < 30:
        raise ValueError("Job description is empty or too short to evaluate. Provide at least 30 characters.")
    if len(resume) > 100_000 or len(jd) > 100_000:
        raise ValueError("Resume and job description must each be 100,000 characters or fewer.")

    jd_skills = set(extract_skills(jd))
    resume_skills = set(extract_skills(resume))
    matched = sorted(jd_skills & resume_skills)
    missing = sorted(jd_skills - resume_skills)
    skill_score = _percent(len(matched), len(jd_skills), 50)

    jd_terms = _tokens(jd)
    resume_terms = _tokens(resume)
    alignment = _percent(len(jd_terms & resume_terms), len(jd_terms), 0)
    breakdown = {
        "skills_matching": skill_score,
        "relevant_experience": _experience_score(resume, jd),
        "project_alignment": _project_score(resume, jd_terms, jd_skills),
        "resume_structure": _structure_score(resume),
    }
    ats_score = round(
        breakdown["skills_matching"] * 0.45
        + breakdown["relevant_experience"] * 0.25
        + breakdown["project_alignment"] * 0.20
        + breakdown["resume_structure"] * 0.10
    )
    mismatch, target_role = _role_mismatch(resume, jd, alignment)
    suggestions = _suggestions(matched, missing, breakdown, mismatch)
    return {
        "ats_score": max(0, min(100, ats_score)),
        "score_breakdown": breakdown,
        "matched_skills": matched,
        "missing_skills": missing,
        "role_mismatch": mismatch,
        "target_role": target_role,
        "role_alignment_percent": alignment,
        "suggestions": suggestions,
        "notes": [] if jd_skills else ["No skills from the built-in skill catalog were recognized in the job description; skill score is neutral (50)."],
    }