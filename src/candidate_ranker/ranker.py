"""Evidence-based multi-signal ranking with transparent component scores."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from .taxonomy import RELATED_SKILLS
from .text import (
    build_idf_from_tokens,
    cosine_similarity,
    cosine_token_lists,
    extract_capabilities,
    extract_domains,
    extract_skills,
    normalize,
    role_family,
    seniority,
    tokens,
    top_evidence_snippets,
)


@dataclass(frozen=True)
class RankingConfig:
    # Fit weights sum to one. Activity is blended separately and conservatively.
    skill_weight: float = 0.30
    capability_weight: float = 0.16
    semantic_weight: float = 0.16
    title_weight: float = 0.12
    experience_weight: float = 0.11
    career_weight: float = 0.07
    domain_weight: float = 0.04
    education_weight: float = 0.02
    evidence_weight: float = 0.02
    activity_weight: float = 0.08
    related_skill_credit: float = 0.55
    missing_required_penalty: float = 0.12
    max_missing_penalty: float = 0.38
    explicit_constraint_penalty: float = 0.18
    explanation_limit: int = 200

    def __post_init__(self) -> None:
        fit_total = sum((
            self.skill_weight,
            self.capability_weight,
            self.semantic_weight,
            self.title_weight,
            self.experience_weight,
            self.career_weight,
            self.domain_weight,
            self.education_weight,
            self.evidence_weight,
        ))
        if not math.isclose(fit_total, 1.0, abs_tol=1e-9):
            raise ValueError(f"Fit weights must sum to 1.0, got {fit_total}")
        if not 0 <= self.activity_weight <= 0.2:
            raise ValueError("activity_weight must be between 0 and 0.2")


@dataclass
class JobProfile:
    text: str
    title: str
    required_skills: set[str] = field(default_factory=set)
    preferred_skills: set[str] = field(default_factory=set)
    capabilities: set[str] = field(default_factory=set)
    domains: set[str] = field(default_factory=set)
    min_years: float | None = None
    degree_required: bool = False
    degree_preferred: bool = False
    work_mode: str | None = None
    work_authorization_required: bool = False
    responsibilities: list[str] = field(default_factory=list)


REQUIRED_CUES = ("required", "must", "need", "minimum", "mandatory", "essential")
PREFERRED_CUES = ("preferred", "nice to have", "bonus", "plus", "desirable")
RESPONSIBILITY_CUES = (
    "build", "design", "develop", "deliver", "deploy", "lead", "manage", "own",
    "partner", "create", "drive", "operate", "monitor", "improve", "scale",
)
DEGREE_RE = re.compile(r"\b(bachelor'?s?|master'?s?|phd|doctorate|b\.?s\.?|m\.?s\.?)\b", re.I)
YEAR_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?!\s+old)", re.I)
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
IMPACT_RE = re.compile(
    r"\b(increased|decreased|reduced|improved|grew|saved|launched|scaled|led|"
    r"owned|delivered|built|deployed|automated|optimized|generated)\b",
    re.I,
)


def _sentences(text: str) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            blocks.append(" ".join(current))
            current.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush()
        elif line.startswith(("-", "*", "#")) or line.endswith(":"):
            flush()
            blocks.append(line)
        else:
            current.append(line)
    flush()

    return [
        part.strip(" \t")
        for block in blocks
        for part in re.split(r"(?<=[.!?;])\s+", block)
        if part.strip()
    ]


def _work_mode(text: str) -> str | None:
    value = normalize(text)
    has_remote = bool(re.search(r"\b(remote[- ]only|fully remote|remote)\b", value))
    has_hybrid = bool(re.search(r"\bhybrid\b", value))
    if has_remote and has_hybrid:
        return "flexible"
    if has_remote:
        return "remote"
    if has_hybrid:
        return "hybrid"
    if re.search(r"\b(on[- ]?site|in[- ]office|office based)\b", value):
        return "onsite"
    return None


def parse_job(text: str) -> JobProfile:
    lines = _sentences(text)
    title_match = re.search(r"(?:job\s+title|position|role)\s*:\s*([^\n\r]+)", text, re.I)
    title = title_match.group(1).strip() if title_match else (
        re.sub(r"^#+\s*", "", lines[0]).strip() if lines else ""
    )

    required: set[str] = set()
    preferred: set[str] = set()
    all_skills = extract_skills(text)
    section: str | None = None
    responsibilities: list[str] = []
    for sentence in lines:
        sentence_skills = extract_skills(sentence)
        lowered = normalize(sentence)
        is_bullet = sentence.lstrip().startswith(("-", "*"))
        heading = lowered.strip(" :-")
        if heading in {"required", "requirements", "must have", "must haves", "essential"}:
            section = "required"
            continue
        if heading in {"preferred", "preferences", "nice to have", "nice to haves", "bonus"}:
            section = "preferred"
            continue
        if any(cue in lowered for cue in PREFERRED_CUES):
            preferred.update(sentence_skills)
        elif any(cue in lowered for cue in REQUIRED_CUES):
            required.update(sentence_skills)
        elif section == "preferred" and is_bullet:
            preferred.update(sentence_skills)
        elif section == "required" and is_bullet:
            required.update(sentence_skills)
        elif section and not is_bullet:
            section = None
        if any(re.search(rf"\b{cue}\b", lowered) for cue in RESPONSIBILITY_CUES):
            responsibilities.append(sentence)
    contextual = all_skills - required - preferred
    if required:
        preferred.update(contextual)
    else:
        required.update(contextual)

    years = [float(value) for value in YEAR_RE.findall(text)]
    degree_sentences = [normalize(sentence) for sentence in lines if DEGREE_RE.search(sentence)]
    authorization_required = bool(re.search(
        r"(?:must|required to|need to).{0,30}(?:authorized|authorised|work authorization|work permit)",
        normalize(text),
    ))
    return JobProfile(
        text=text,
        title=title,
        required_skills=required,
        preferred_skills=preferred,
        capabilities=extract_capabilities(text),
        domains=extract_domains(text),
        min_years=min(years) if years else None,
        degree_required=any(any(cue in sentence for cue in REQUIRED_CUES) for sentence in degree_sentences),
        degree_preferred=any(any(cue in sentence for cue in PREFERRED_CUES) for sentence in degree_sentences),
        work_mode=_work_mode(text),
        work_authorization_required=authorization_required,
        responsibilities=responsibilities,
    )


def job_profile_as_dict(profile: JobProfile) -> dict[str, Any]:
    return {
        "title": profile.title,
        "required_skills": sorted(profile.required_skills),
        "preferred_skills": sorted(profile.preferred_skills),
        "capabilities": sorted(profile.capabilities),
        "domains": sorted(profile.domains),
        "minimum_years": profile.min_years,
        "degree_required": profile.degree_required,
        "degree_preferred": profile.degree_preferred,
        "work_mode": profile.work_mode,
        "work_authorization_required": profile.work_authorization_required,
        "responsibilities": profile.responsibilities,
    }


def _candidate_text(candidate: dict[str, Any]) -> str:
    # Names, contact data, location, activity, and protected fields never enter fit text.
    fields = (
        "title", "summary", "skills", "experience", "education", "projects",
        "certifications", "industry", "languages",
    )
    return " ".join(str(candidate.get(field, "")) for field in fields)


def _candidate_years(candidate: dict[str, Any]) -> float | None:
    explicit = str(candidate.get("years_experience", ""))
    match = re.search(r"\d+(?:\.\d+)?", explicit)
    if match:
        return float(match.group())
    values = [float(value) for value in YEAR_RE.findall(str(candidate.get("experience", "")))]
    return max(values) if values else None


def _skill_match(required: str, candidate_skills: set[str], related_credit: float) -> tuple[float, str | None]:
    if required in candidate_skills:
        return 1.0, required
    related = RELATED_SKILLS.get(required, set()) & candidate_skills
    if related:
        return related_credit, sorted(related)[0]
    return 0.0, None


def _title_score(job_title: str, candidate_title: str) -> tuple[float, str]:
    if not job_title or not candidate_title:
        return 0.0, "Title evidence unavailable"
    lexical = cosine_similarity(job_title, candidate_title)
    job_family, candidate_family = role_family(job_title), role_family(candidate_title)
    family = 1.0 if job_family and job_family == candidate_family else 0.0
    score = max(lexical, 0.85 * family + 0.15 * lexical)
    job_level, candidate_level = seniority(job_title), seniority(candidate_title)
    if job_level is not None and candidate_level is not None and candidate_level < job_level:
        score *= max(0.45, 1 - 0.2 * (job_level - candidate_level))
    detail = "Role family and level align" if family else "Role title has partial contextual alignment"
    return min(score, 1.0), detail


def _experience_score(min_years: float | None, candidate_years: float | None) -> tuple[float, str]:
    if min_years is None:
        return 0.75, "No explicit experience threshold in job description"
    if candidate_years is None:
        return 0.45, "Experience duration not stated"
    ratio = candidate_years / max(min_years, 1)
    if ratio >= 1:
        return min(1.0, 0.9 + 0.04 * (ratio - 1)), f"{candidate_years:g} years meets {min_years:g}-year minimum"
    return max(0.1, ratio ** 1.5), f"{candidate_years:g} years below {min_years:g}-year minimum"


def _education_score(profile: JobProfile, education: str) -> tuple[float, str]:
    has_degree = bool(DEGREE_RE.search(education))
    if profile.degree_required:
        return (1.0, "Required degree evidence found") if has_degree else (0.2, "Required degree not evidenced")
    if profile.degree_preferred:
        return (1.0, "Preferred degree evidence found") if has_degree else (0.55, "Preferred degree not evidenced")
    return 0.75, "Education is not an explicit job requirement"


def _capability_score(profile: JobProfile, candidate_text: str) -> tuple[float, list[str], list[str]]:
    candidate_capabilities = extract_capabilities(candidate_text)
    matched = sorted(profile.capabilities & candidate_capabilities)
    missing = sorted(profile.capabilities - candidate_capabilities)
    if not profile.capabilities:
        return 0.72, matched, missing
    # Missing capability evidence is softer than a missing explicit skill.
    return (0.15 + 0.85 * len(matched) / len(profile.capabilities)), matched, missing


def _domain_score(profile: JobProfile, candidate_text: str) -> tuple[float, list[str]]:
    if not profile.domains:
        return 0.72, []
    matched = sorted(profile.domains & extract_domains(candidate_text))
    return (0.35 + 0.65 * len(matched) / len(profile.domains)), matched


def _career_evidence_score(candidate: dict[str, Any], candidate_text: str) -> tuple[float, list[str]]:
    impact_verbs = sorted({match.lower() for match in IMPACT_RE.findall(candidate_text)})
    quantified = bool(PERCENT_RE.search(candidate_text) or re.search(r"\b\d+(?:\.\d+)?x\b", candidate_text, re.I))
    narrative_fields = sum(bool(candidate.get(field)) for field in ("experience", "projects", "summary"))
    score = 0.32 + 0.08 * min(3, narrative_fields) + 0.06 * min(4, len(impact_verbs)) + 0.16 * quantified
    evidence: list[str] = []
    if impact_verbs:
        evidence.append(f"Outcome-oriented career evidence: {', '.join(impact_verbs[:4])}")
    if quantified:
        evidence.append("Quantified impact is present")
    return min(1.0, score), evidence


def _parse_ratio(value: object) -> float | None:
    text = normalize(value)
    if not text:
        return None
    percent = PERCENT_RE.search(text)
    if percent:
        return min(1.0, float(percent.group(1)) / 100)
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return None
    number = float(match.group())
    return min(1.0, number / 100 if number > 1 else number)


def _parse_bool(value: object) -> bool | None:
    text = normalize(value)
    if not text:
        return None
    if text in {"true", "yes", "y", "1", "open", "active", "actively looking", "available"}:
        return True
    if text in {"false", "no", "n", "0", "closed", "not looking", "unavailable"}:
        return False
    return None


def _days_since_active(candidate: dict[str, Any], as_of: date) -> float | None:
    explicit = re.search(r"\d+(?:\.\d+)?", str(candidate.get("last_active_days", "")))
    if explicit:
        return max(0.0, float(explicit.group()))
    value = str(candidate.get("last_active_at", "")).strip()
    if not value:
        return None
    try:
        activity_date = datetime.fromisoformat(value.replace("Z", "+00:00")).date()
        return max(0.0, float((as_of - activity_date).days))
    except ValueError:
        return None


def _availability_score(value: object, as_of: date) -> tuple[float, str] | None:
    text = normalize(value)
    if not text:
        return None
    if any(term in text for term in ("immediate", "available now", "immediately")):
        return 1.0, "Available immediately"
    days_match = re.search(r"(\d+)\s*(?:day|days)", text)
    if days_match:
        days = float(days_match.group(1))
        return math.exp(-days / 75), f"Availability in {days:g} day(s)"
    try:
        available_date = datetime.fromisoformat(text.replace("Z", "+00:00")).date()
        days = max(0, (available_date - as_of).days)
        return math.exp(-days / 75), f"Available in {days} day(s)"
    except ValueError:
        return None


def _readiness_score(candidate: dict[str, Any], as_of: date) -> tuple[float, bool, list[str], dict[str, Any]]:
    signals: list[tuple[float, float]] = []
    reasons: list[str] = []
    days = _days_since_active(candidate, as_of)
    if days is not None:
        recency = math.exp(-days / 75)
        signals.append((recency, 0.30))
        reasons.append(f"Last active {days:g} day(s) ago")

    response_rate = _parse_ratio(candidate.get("response_rate", ""))
    if response_rate is not None:
        signals.append((response_rate, 0.20))
        reasons.append(f"Response rate {response_rate:.0%}")

    completeness = _parse_ratio(candidate.get("profile_completeness", ""))
    if completeness is not None:
        signals.append((completeness, 0.10))
        reasons.append(f"Profile completeness {completeness:.0%}")

    open_to_work = _parse_bool(candidate.get("open_to_work", ""))
    if open_to_work is not None:
        signals.append((1.0 if open_to_work else 0.15, 0.25))
        reasons.append("Open to work" if open_to_work else "Not marked open to work")

    availability = _availability_score(candidate.get("availability", ""), as_of)
    if availability is not None:
        availability_value, availability_reason = availability
        signals.append((availability_value, 0.15))
        reasons.append(availability_reason)

    if not signals:
        return 0.5, False, [], {"activity_signals_available": False}
    total_weight = sum(weight for _, weight in signals)
    score = sum(value * weight for value, weight in signals) / total_weight
    return score, True, reasons, {
        "activity_signals_available": True,
        "last_active_days": days,
        "response_rate": response_rate,
        "profile_completeness": completeness,
        "open_to_work": open_to_work,
        "availability": str(candidate.get("availability", "")) or None,
    }


def _constraint_review(profile: JobProfile, candidate: dict[str, Any]) -> tuple[int, list[str]]:
    conflicts = 0
    concerns: list[str] = []
    candidate_mode = _work_mode(str(candidate.get("work_mode", "")))
    if profile.work_mode == "onsite" and candidate_mode == "remote":
        conflicts += 1
        concerns.append("Explicit remote-only preference conflicts with onsite role")
    if profile.work_mode == "remote" and candidate_mode == "onsite":
        concerns.append("Candidate preference is onsite while role is remote")

    if profile.work_authorization_required:
        authorization = _parse_bool(candidate.get("work_authorization", ""))
        if authorization is False:
            conflicts += 1
            concerns.append("Work authorization requirement is explicitly unmet")
        elif authorization is None:
            concerns.append("Work authorization requires verification")
    return conflicts, concerns


def _recommendation(fit_score: float, missing_count: int, conflicts: int) -> str:
    if conflicts:
        return "Constraint review"
    if fit_score >= 75 and missing_count == 0:
        return "Strong match"
    if fit_score >= 62:
        return "Review"
    if fit_score >= 45:
        return "Possible match"
    return "Low match"


class CandidateRanker:
    def __init__(self, config: RankingConfig | None = None, as_of_date: date | None = None):
        self.config = config or RankingConfig()
        self.as_of_date = as_of_date or date.today()

    def rank(self, candidates: list[dict[str, Any]], job_text: str) -> list[dict[str, Any]]:
        if not candidates:
            return []
        profile = parse_job(job_text)
        candidate_texts = [_candidate_text(candidate) for candidate in candidates]
        job_tokens = tokens(job_text)
        candidate_tokens = [tokens(text) for text in candidate_texts]
        idf = build_idf_from_tokens([job_tokens, *candidate_tokens])
        raw_results = [
            self._score(candidate, text, text_tokens, job_tokens, profile, idf)
            for candidate, text, text_tokens in zip(candidates, candidate_texts, candidate_tokens)
        ]
        raw_results.sort(key=lambda item: (-item["_sort_score"], -item["fit_score"], str(item["candidate_id"])))
        for rank, result in enumerate(raw_results, start=1):
            result["rank"] = rank
            if rank <= self.config.explanation_limit:
                result["evidence_snippets"] = top_evidence_snippets(
                    profile.text,
                    result["_candidate_text"],
                    idf,
                )
            else:
                result["evidence_snippets"] = []
            result.pop("_sort_score", None)
            result.pop("_candidate_text", None)
        return raw_results

    def _score(
        self,
        candidate: dict[str, Any],
        candidate_text: str,
        candidate_tokens: list[str],
        job_tokens: list[str],
        profile: JobProfile,
        idf: dict[str, float],
    ) -> dict[str, Any]:
        config = self.config
        candidate_skills = extract_skills(candidate_text)
        matched_required: list[str] = []
        matched_preferred: list[str] = []
        related_matches: list[str] = []
        missing: list[str] = []
        required_credits: list[float] = []

        for skill in sorted(profile.required_skills):
            credit, evidence = _skill_match(skill, candidate_skills, config.related_skill_credit)
            required_credits.append(credit)
            if credit == 1:
                matched_required.append(skill)
            elif credit > 0:
                related_matches.append(f"{skill} via {evidence}")
            else:
                missing.append(skill)
        for skill in sorted(profile.preferred_skills):
            credit, evidence = _skill_match(skill, candidate_skills, config.related_skill_credit)
            if credit > 0:
                matched_preferred.append(skill if credit == 1 else f"{skill} via {evidence}")

        required_score = sum(required_credits) / len(required_credits) if required_credits else 0.72
        preferred_score = len(matched_preferred) / len(profile.preferred_skills) if profile.preferred_skills else 0.72
        skill_score = 0.82 * required_score + 0.18 * preferred_score

        capability_score, matched_capabilities, missing_capabilities = _capability_score(profile, candidate_text)
        semantic_raw = cosine_token_lists(job_tokens, candidate_tokens, idf)
        # Cosine is conservative on long resumes; square-root calibration preserves ordering.
        semantic_score = math.sqrt(max(0.0, semantic_raw))
        title_score, title_detail = _title_score(profile.title, str(candidate.get("title", "")))
        years = _candidate_years(candidate)
        experience_score, experience_detail = _experience_score(profile.min_years, years)
        education_score, education_detail = _education_score(profile, str(candidate.get("education", "")))
        domain_score, matched_domains = _domain_score(profile, candidate_text)
        career_score, career_evidence = _career_evidence_score(candidate, candidate_text)

        job_terms = set(job_tokens)
        candidate_terms = set(candidate_tokens)
        shared_terms = job_terms & candidate_terms
        evidence_terms = sorted(shared_terms, key=lambda term: (-idf.get(term, 1.0), term))[:6]
        evidence_score = min(1.0, len(candidate_terms & job_terms) / max(8, min(20, len(job_terms))))

        components = {
            "skills": round(skill_score * 100, 2),
            "capability_alignment": round(capability_score * 100, 2),
            "semantic_relevance": round(semantic_score * 100, 2),
            "title_alignment": round(title_score * 100, 2),
            "experience": round(experience_score * 100, 2),
            "career_evidence": round(career_score * 100, 2),
            "domain_alignment": round(domain_score * 100, 2),
            "education": round(education_score * 100, 2),
            "evidence_density": round(evidence_score * 100, 2),
        }
        weighted_fit = (
            config.skill_weight * skill_score
            + config.capability_weight * capability_score
            + config.semantic_weight * semantic_score
            + config.title_weight * title_score
            + config.experience_weight * experience_score
            + config.career_weight * career_score
            + config.domain_weight * domain_score
            + config.education_weight * education_score
            + config.evidence_weight * evidence_score
        )
        missing_fraction = len(missing) / len(profile.required_skills) if profile.required_skills else 0.0
        requirement_penalty = min(config.max_missing_penalty, config.missing_required_penalty * len(missing))
        conflicts, constraint_concerns = _constraint_review(profile, candidate)
        constraint_penalty = min(0.5, config.explicit_constraint_penalty * conflicts)
        fit = max(0.0, weighted_fit * (1 - requirement_penalty) * (1 - constraint_penalty))

        readiness, has_activity, activity_reasons, activity_audit = _readiness_score(candidate, self.as_of_date)
        shortlist = (
            (1 - config.activity_weight) * fit + config.activity_weight * readiness
            if has_activity else fit
        )

        evidence_fields = [
            bool(candidate.get("title")), bool(candidate.get("skills")), bool(candidate.get("experience")),
            bool(candidate.get("summary") or candidate.get("projects")),
        ]
        confidence = 0.55 + 0.1 * sum(evidence_fields) - 0.15 * missing_fraction
        confidence = min(0.95, max(0.35, confidence))

        strengths: list[str] = []
        if matched_required:
            strengths.append(f"Direct evidence for {len(matched_required)} required skill(s)")
        if related_matches:
            strengths.append(f"Transferable evidence: {', '.join(related_matches[:3])}")
        if matched_capabilities:
            strengths.append(f"Demonstrated capabilities: {', '.join(matched_capabilities[:4])}")
        if matched_domains:
            strengths.append(f"Relevant domain: {', '.join(matched_domains)}")
        if title_score >= 0.75:
            strengths.append(title_detail)
        if profile.min_years and years and years >= profile.min_years:
            strengths.append(experience_detail)
        strengths.extend(career_evidence[:2])

        concerns = [f"No evidence for required skill: {skill}" for skill in missing]
        if profile.min_years and (years is None or years < profile.min_years):
            concerns.append(experience_detail)
        if profile.degree_required and education_score < 1:
            concerns.append(education_detail)
        concerns.extend(constraint_concerns)

        fit_score = round(fit * 100, 2)
        score = round(shortlist * 100, 2)
        recommendation = _recommendation(fit_score, len(missing), conflicts)
        explanation = (
            f"{recommendation}. Fit {fit_score:.0f}/100; skills {components['skills']:.0f}, "
            f"capabilities {components['capability_alignment']:.0f}, role "
            f"{components['title_alignment']:.0f}, experience {components['experience']:.0f}. "
            f"Readiness {'contributed' if has_activity else 'not scored (no activity data)'}."
        )
        return {
            "_sort_score": shortlist,
            "_candidate_text": candidate_text,
            "candidate_id": str(candidate["candidate_id"]),
            "candidate_name": str(candidate.get("name", "")),
            "score": score,
            "fit_score": fit_score,
            "readiness_score": round(readiness * 100, 2) if has_activity else None,
            "confidence": round(confidence, 2),
            "recommendation": recommendation,
            "matched_required_skills": matched_required,
            "matched_preferred_skills": matched_preferred,
            "missing_required_skills": missing,
            "matched_capabilities": matched_capabilities,
            "missing_capabilities": missing_capabilities,
            "strengths": strengths,
            "concerns": concerns,
            "activity_reasons": activity_reasons,
            "evidence_snippets": [],
            "explanation": explanation,
            "component_scores": components,
            "transferable_skill_matches": related_matches,
            "evidence_terms": evidence_terms,
            "audit": {
                "candidate_years": years,
                "job_min_years": profile.min_years,
                "required_skill_count": len(profile.required_skills),
                "preferred_skill_count": len(profile.preferred_skills),
                "job_capabilities": sorted(profile.capabilities),
                "job_domains": sorted(profile.domains),
                "job_work_mode": profile.work_mode,
                "requirement_penalty": round(requirement_penalty, 4),
                "constraint_penalty": round(constraint_penalty, 4),
                "activity_weight": config.activity_weight if has_activity else 0.0,
                "as_of_date": self.as_of_date.isoformat(),
                "sensitive_attributes_used": False,
                **activity_audit,
            },
        }
