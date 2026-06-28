"""Challenge-specific ranker for the Redrob Senior AI Engineer role."""

from __future__ import annotations

import csv
import heapq
import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .storage import CandidateRepository

AS_OF_DATE = date(2026, 6, 28)
CONSULTING_COMPANIES = {
    "accenture", "capgemini", "cognizant", "hcl", "hcl technologies", "infosys",
    "mindtree", "ltimindtree", "tata consultancy services", "tcs", "tech mahindra",
    "wipro",
}
PRODUCT_INDUSTRIES = {
    "software", "saas", "internet", "e-commerce", "ecommerce", "fintech",
    "hr tech", "recruiting", "marketplace", "technology", "social media",
}
TECHNICAL_TITLES = (
    "ai engineer", "ml engineer", "machine learning", "data scientist",
    "applied scientist", "search engineer", "ranking engineer", "nlp engineer",
    "software engineer", "backend engineer", "data engineer", "research engineer",
)


def _pattern(*terms: str) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True)), re.I)


EMBEDDING_TERMS = (
    "embedding", "sentence-transformer", "sentence transformer", "dense retrieval",
    "semantic search", "dual encoder", "bi-encoder", "bge", "e5 model",
)
VECTOR_TERMS = (
    "vector database", "vector db", "vector search", "hybrid search", "hybrid retrieval",
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", "faiss",
)
RANKING_TERMS = (
    "ranking", "ranker", "learning to rank", "learning-to-rank", "recommender",
    "recommendation system", "search relevance", "information retrieval",
    "candidate matching", "retrieval system",
)
EVALUATION_TERMS = (
    "ndcg", "mrr", "mean reciprocal rank", "mean average precision", "precision@",
    "recall@", "hit rate", "ranking evaluation", "relevance metric", "offline evaluation",
    "online evaluation", "a/b test", "ab test", "interleaving", "evaluation framework",
)
PRODUCTION_TERMS = (
    "production", "deployed", "deployment", "shipped", "real users", "serving",
    "latency", "on-call", "monitoring", "drift", "index refresh", "regression",
    "high throughput", "large scale", "at scale", "million", "billion",
)
PYTHON_TERMS = ("python", "pytorch", "fastapi", "django", "flask")
CODE_TERMS = (
    "implemented", "built", "developed", "coded", "engineered", "api", "pipeline",
    "service", "model", "system", "architecture", "optimized", "debugged",
)
OWNERSHIP_TERMS = (
    "owned", "led", "designed", "architected", "end-to-end", "end to end",
    "from scratch", "founding", "zero to one", "0 to 1", "mentored", "roadmap",
    "partnered with product", "product manager", "stakeholder",
)
NLP_TERMS = (
    "nlp", "natural language", "information retrieval", "search", "text",
    "language model", "llm", "recommendation", "ranking",
)
CV_SPEECH_TERMS = (
    "computer vision", "image classification", "object detection", "opencv",
    "speech recognition", "tts", "text to speech", "robotics",
)
FINE_TUNING_TERMS = ("lora", "qlora", "peft", "fine-tun", "instruction tuning")
LANGCHAIN_TERMS = ("langchain", "llamaindex", "prompt engineering", "openai api")
RESEARCH_TERMS = ("research scientist", "academic lab", "phd researcher", "postdoc", "postdoctoral")
EXTERNAL_TERMS = ("open source", "open-source", "github", "conference", "paper", "publication", "talk")

EMBEDDING_RE = _pattern(*EMBEDDING_TERMS)
VECTOR_RE = _pattern(*VECTOR_TERMS)
RANKING_RE = _pattern(*RANKING_TERMS)
EVALUATION_RE = _pattern(*EVALUATION_TERMS)
PRODUCTION_RE = _pattern(*PRODUCTION_TERMS)
PYTHON_RE = _pattern(*PYTHON_TERMS)
CODE_RE = _pattern(*CODE_TERMS)
OWNERSHIP_RE = _pattern(*OWNERSHIP_TERMS)
NLP_RE = _pattern(*NLP_TERMS)
CV_SPEECH_RE = _pattern(*CV_SPEECH_TERMS)
FINE_TUNING_RE = _pattern(*FINE_TUNING_TERMS)
LANGCHAIN_RE = _pattern(*LANGCHAIN_TERMS)
RESEARCH_RE = _pattern(*RESEARCH_TERMS)
EXTERNAL_RE = _pattern(*EXTERNAL_TERMS)
QUANTIFIED_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|x|k\b|m\b|million|billion|ms\b|gb\b)", re.I)
CONCEPT_TERMS = {
    "embedding": EMBEDDING_TERMS,
    "vector": VECTOR_TERMS,
    "ranking": RANKING_TERMS,
    "evaluation": EVALUATION_TERMS,
    "production": PRODUCTION_TERMS,
    "python": PYTHON_TERMS,
    "code": CODE_TERMS,
    "ownership": OWNERSHIP_TERMS,
    "nlp": NLP_TERMS,
    "cv_speech": CV_SPEECH_TERMS,
    "fine_tuning": FINE_TUNING_TERMS,
    "langchain": LANGCHAIN_TERMS,
    "research": RESEARCH_TERMS,
    "external": EXTERNAL_TERMS,
}

PROFICIENCY_WEIGHT = {
    "beginner": 0.25,
    "intermediate": 0.50,
    "advanced": 0.78,
    "expert": 1.0,
}


@dataclass(frozen=True)
class ChallengeWeights:
    retrieval_depth: float = 0.24
    production_shipping: float = 0.19
    evaluation_rigor: float = 0.15
    role_recent_coding: float = 0.15
    python_engineering: float = 0.10
    product_ownership: float = 0.09
    experience_fit: float = 0.08
    fit_blend: float = 0.82
    readiness_blend: float = 0.13
    credibility_blend: float = 0.05


def _date(value: object) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _months_between(start: date, end: date) -> int:
    return max(0, (end.year - start.year) * 12 + end.month - start.month)


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, value))


def _concepts(text: str) -> set[str]:
    normalized = text.lower()
    return {
        concept
        for concept, terms in CONCEPT_TERMS.items()
        if any(term in normalized for term in terms)
    }


def _career_entries(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    entries = candidate.get("career_history", [])
    return entries if isinstance(entries, list) else []


def _skills(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    skills = candidate.get("skills", [])
    return skills if isinstance(skills, list) else []


def _skill_evidence(candidate: dict[str, Any]) -> dict[str, tuple[float, list[str]]]:
    assessments = {
        str(name).lower(): float(score)
        for name, score in candidate.get("redrob_signals", {}).get("skill_assessment_scores", {}).items()
        if isinstance(score, (int, float))
    }
    evidence: dict[str, tuple[float, list[str]]] = {
        concept: (0.0, [])
        for concept in ("embedding", "vector", "ranking", "evaluation", "python")
    }
    for skill in _skills(candidate):
        name = str(skill.get("name", ""))
        concepts = _concepts(name) & evidence.keys()
        if not concepts:
            continue
        proficiency = PROFICIENCY_WEIGHT.get(str(skill.get("proficiency", "")).lower(), 0.35)
        months = max(0.0, float(skill.get("duration_months") or 0))
        duration_trust = 0.45 + 0.55 * min(1.0, months / 30)
        endorsements = max(0.0, float(skill.get("endorsements") or 0))
        endorsement_trust = min(0.10, math.log1p(endorsements) / 45)
        assessment = assessments.get(name.lower())
        assessment_trust = 0.0 if assessment is None else 0.15 * assessment / 100
        strength = min(1.0, proficiency * duration_trust + endorsement_trust + assessment_trust)
        for concept in concepts:
            best, names = evidence[concept]
            evidence[concept] = (max(best, strength), [*names, name])
    return evidence


def _career_evidence(
    entries: list[dict[str, Any]],
    concepts: list[set[str]],
) -> dict[str, tuple[float, list[int]]]:
    evidence: dict[str, tuple[float, list[int]]] = {
        concept: (0.0, [])
        for concept in (
            "embedding", "vector", "ranking", "evaluation", "python",
            "production", "ownership",
        )
    }
    for index, (entry, flags) in enumerate(zip(entries, concepts)):
        text = f"{entry.get('title', '')} {entry.get('description', '')}"
        for concept in evidence:
            if concept not in flags:
                continue
            best, matched = evidence[concept]
            detail = len(str(entry.get("description", "")))
            production = "production" in flags
            quantified = bool(QUANTIFIED_RE.search(text))
            strength = 0.58 + min(0.16, detail / 2_000) + 0.16 * production + 0.10 * quantified
            if concept in {"embedding", "vector", "ranking"} and not production:
                strength *= 0.58
            evidence[concept] = (max(best, min(1.0, strength)), [*matched, index])
    return evidence


def _experience_fit(years: float) -> float:
    if 5 <= years <= 9:
        return 1.0
    if 4 <= years < 5 or 9 < years <= 11:
        return 0.82
    if 3 <= years < 4 or 11 < years <= 13:
        return 0.58
    return 0.30


def _anomaly_risk(candidate: dict[str, Any]) -> tuple[float, list[str]]:
    profile = candidate.get("profile", {})
    years = float(profile.get("years_of_experience") or 0)
    experience_months = years * 12
    anomalies: list[str] = []
    severity = 0.0

    intervals: list[tuple[date, date]] = []
    for entry in _career_entries(candidate):
        start = _date(entry.get("start_date"))
        end = AS_OF_DATE if entry.get("is_current") else _date(entry.get("end_date"))
        stated = int(entry.get("duration_months") or 0)
        if start and end:
            actual = _months_between(start, end)
            intervals.append((start, end))
            if abs(actual - stated) > 4:
                severity += 0.16
                anomalies.append("career duration/date mismatch")
        if entry.get("is_current") and entry.get("end_date"):
            severity += 0.20
            anomalies.append("current role has an end date")
        if not entry.get("is_current") and not entry.get("end_date"):
            severity += 0.16
            anomalies.append("past role has no end date")
        if start and start > AS_OF_DATE:
            severity += 0.30
            anomalies.append("career starts in the future")

    intervals.sort()
    for (_, left_end), (right_start, _) in zip(intervals, intervals[1:]):
        if _months_between(right_start, left_end) > 8:
            severity += 0.12
            anomalies.append("materially overlapping full-time roles")
            break

    expert_zero = 0
    impossible_duration = 0
    for skill in _skills(candidate):
        months = float(skill.get("duration_months") or 0)
        if str(skill.get("proficiency", "")).lower() == "expert" and months < 3:
            expert_zero += 1
        if experience_months and months > experience_months + 18:
            impossible_duration += 1
    if expert_zero >= 3:
        severity += min(0.55, 0.12 * expert_zero)
        anomalies.append(f"{expert_zero} expert skills with negligible duration")
    if impossible_duration >= 2:
        severity += min(0.45, 0.10 * impossible_duration)
        anomalies.append(f"{impossible_duration} skill durations exceed career length")

    signals = candidate.get("redrob_signals", {})
    signup = _date(signals.get("signup_date"))
    active = _date(signals.get("last_active_date"))
    if signup and active and active < signup:
        severity += 0.32
        anomalies.append("activity predates signup")
    if active and active > AS_OF_DATE:
        severity += 0.30
        anomalies.append("last activity is in the future")

    return min(1.0, severity), sorted(set(anomalies))


def _readiness(candidate: dict[str, Any]) -> tuple[float, dict[str, float]]:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    active = _date(signals.get("last_active_date"))
    days_active = max(0, (AS_OF_DATE - active).days) if active else 365
    recency = math.exp(-days_active / 75)
    open_to_work = 1.0 if signals.get("open_to_work_flag") else 0.15
    response = _bounded(float(signals.get("recruiter_response_rate") or 0))
    response_hours = max(0.0, float(signals.get("avg_response_time_hours") or 240))
    response_speed = math.exp(-response_hours / 120)
    notice = max(0.0, float(signals.get("notice_period_days") or 0))
    notice_score = math.exp(-max(0.0, notice - 15) / 75)
    interview = _bounded(float(signals.get("interview_completion_rate") or 0))
    applications = min(1.0, max(0.0, float(signals.get("applications_submitted_30d") or 0)) / 5)

    location = str(profile.get("location", "")).lower()
    country = str(profile.get("country", "")).lower()
    preferred_city = any(city in location for city in (
        "pune", "noida", "hyderabad", "mumbai", "delhi", "gurgaon", "bengaluru", "bangalore",
    ))
    if preferred_city:
        logistics = 1.0
    elif country == "india" and signals.get("willing_to_relocate"):
        logistics = 0.85
    elif country == "india":
        logistics = 0.58
    elif signals.get("willing_to_relocate"):
        logistics = 0.38
    else:
        logistics = 0.10

    components = {
        "activity_recency": recency,
        "open_to_work": open_to_work,
        "response_rate": response,
        "response_speed": response_speed,
        "notice_period": notice_score,
        "interview_completion": interview,
        "active_search": applications,
        "location_logistics": logistics,
    }
    weights = {
        "activity_recency": 0.20,
        "open_to_work": 0.14,
        "response_rate": 0.18,
        "response_speed": 0.08,
        "notice_period": 0.14,
        "interview_completion": 0.08,
        "active_search": 0.06,
        "location_logistics": 0.12,
    }
    return sum(components[key] * weights[key] for key in weights), components


def _credibility(
    candidate: dict[str, Any],
    career_text: str,
    anomaly_risk: float,
) -> tuple[float, dict[str, float]]:
    signals = candidate.get("redrob_signals", {})
    assessments = signals.get("skill_assessment_scores", {})
    assessment_score = (
        sum(float(value) for value in assessments.values()) / (100 * len(assessments))
        if assessments else 0.35
    )
    github = float(signals.get("github_activity_score") or -1)
    github_score = 0.35 if github < 0 else github / 100
    verification = sum(bool(signals.get(key)) for key in (
        "verified_email", "verified_phone", "linkedin_connected",
    )) / 3
    completeness = float(signals.get("profile_completeness_score") or 0) / 100
    external = 1.0 if EXTERNAL_RE.search(career_text) else github_score
    components = {
        "assessments": _bounded(assessment_score),
        "github_or_external": _bounded(external),
        "profile_completeness": _bounded(completeness),
        "verification": verification,
        "profile_consistency": 1 - anomaly_risk,
    }
    score = (
        0.24 * components["assessments"]
        + 0.20 * components["github_or_external"]
        + 0.16 * components["profile_completeness"]
        + 0.10 * components["verification"]
        + 0.30 * components["profile_consistency"]
    )
    return score, components


class RedrobChallengeRanker:
    def __init__(self, weights: ChallengeWeights | None = None):
        self.weights = weights or ChallengeWeights()

    def score_candidate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        profile = candidate.get("profile", {})
        entries = _career_entries(candidate)
        entry_texts = [
            f"{entry.get('title', '')} {entry.get('industry', '')} {entry.get('description', '')}"
            for entry in entries
        ]
        entry_concepts = [_concepts(text) for text in entry_texts]
        career_concepts = set().union(*entry_concepts) if entry_concepts else set()
        career_text = " ".join(entry_texts)
        current_entries = [entry for entry in entries if entry.get("is_current")]
        recent_text = " ".join(
            f"{entry.get('title', '')} {entry.get('description', '')}" for entry in current_entries
        )
        all_skill_names = " ".join(str(skill.get("name", "")) for skill in _skills(candidate))

        career_evidence = _career_evidence(entries, entry_concepts)
        embedding_career, embedding_entries = career_evidence["embedding"]
        vector_career, vector_entries = career_evidence["vector"]
        ranking_career, ranking_entries = career_evidence["ranking"]
        eval_career, eval_entries = career_evidence["evaluation"]
        python_career, python_entries = career_evidence["python"]
        production_career, production_entries = career_evidence["production"]
        ownership_career, ownership_entries = career_evidence["ownership"]

        skill_evidence = _skill_evidence(candidate)
        embedding_skill, embedding_names = skill_evidence["embedding"]
        vector_skill, vector_names = skill_evidence["vector"]
        ranking_skill, ranking_names = skill_evidence["ranking"]
        eval_skill, eval_names = skill_evidence["evaluation"]
        python_skill, python_names = skill_evidence["python"]

        embedding = max(embedding_career, 0.38 * embedding_skill)
        vector = max(vector_career, 0.38 * vector_skill)
        ranking = max(ranking_career, 0.38 * ranking_skill)
        retrieval_depth = 0.38 * embedding + 0.32 * vector + 0.30 * ranking

        retrieval_entry_indexes = set(embedding_entries + vector_entries + ranking_entries)
        production_retrieval = any(
            "production" in entry_concepts[index]
            for index in retrieval_entry_indexes
        )
        production_shipping = 0.58 * production_career + 0.42 * (1.0 if production_retrieval else 0.0)
        evaluation = max(eval_career, 0.42 * eval_skill)

        current_title = str(profile.get("current_title", ""))
        title_score = 1.0 if any(title in current_title.lower() for title in TECHNICAL_TITLES) else 0.25
        recent_code = 1.0 if "code" in _concepts(recent_text) else 0.20
        role_recent = 0.48 * title_score + 0.52 * recent_code
        python_score = max(python_career, 0.58 * python_skill)

        industries = {str(entry.get("industry", "")).lower() for entry in entries}
        companies = {str(entry.get("company", "")).lower() for entry in entries}
        product_background = 1.0 if industries & PRODUCT_INDUSTRIES else 0.45
        ownership = max(ownership_career, 0.30 if OWNERSHIP_RE.search(str(profile.get("summary", ""))) else 0.0)
        product_ownership = 0.52 * product_background + 0.48 * ownership

        years = float(profile.get("years_of_experience") or 0)
        experience = _experience_fit(years)
        fit_components = {
            "retrieval_depth": retrieval_depth,
            "production_shipping": production_shipping,
            "evaluation_rigor": evaluation,
            "role_recent_coding": role_recent,
            "python_engineering": python_score,
            "product_ownership": product_ownership,
            "experience_fit": experience,
        }
        w = self.weights
        fit = (
            w.retrieval_depth * retrieval_depth
            + w.production_shipping * production_shipping
            + w.evaluation_rigor * evaluation
            + w.role_recent_coding * role_recent
            + w.python_engineering * python_score
            + w.product_ownership * product_ownership
            + w.experience_fit * experience
        )

        consulting_only = bool(companies) and all(
            company in CONSULTING_COMPANIES or industry == "it services"
            for company, industry in zip(
                [str(entry.get("company", "")).lower() for entry in entries],
                [str(entry.get("industry", "")).lower() for entry in entries],
            )
        )
        pure_research = "research" in career_concepts and "production" not in career_concepts
        cv_speech_primary = (
            len(CV_SPEECH_RE.findall(career_text + " " + all_skill_names)) >= 3
            and "nlp" not in career_concepts
        )
        langchain_only = (
            "langchain" in (_concepts(career_text + " " + all_skill_names))
            and not retrieval_entry_indexes
        )
        skill_stuffer = (
            sum(bool(pattern.search(all_skill_names)) for pattern in (
                EMBEDDING_RE, VECTOR_RE, RANKING_RE, EVALUATION_RE, PYTHON_RE, FINE_TUNING_RE,
            )) >= 4
            and len(retrieval_entry_indexes) == 0
        )
        penalties: list[str] = []
        if consulting_only:
            fit *= 0.76
            penalties.append("consulting-only career")
        if pure_research:
            fit *= 0.55
            penalties.append("research without production evidence")
        if cv_speech_primary:
            fit *= 0.68
            penalties.append("CV/speech-heavy profile without career NLP/IR evidence")
        if langchain_only:
            fit *= 0.68
            penalties.append("framework-only AI evidence")
        if skill_stuffer:
            fit = min(fit, 0.34)
            penalties.append("AI keywords are not corroborated by career history")
        if not production_retrieval:
            fit = min(fit, 0.62)
            penalties.append("no production retrieval proof")
        if "code" not in _concepts(recent_text):
            fit *= 0.84
            penalties.append("recent hands-on coding is not evidenced")

        anomaly_risk, anomalies = _anomaly_risk(candidate)
        credibility, credibility_components = _credibility(candidate, career_text, anomaly_risk)
        readiness, readiness_components = _readiness(candidate)
        final = w.fit_blend * fit + w.readiness_blend * readiness + w.credibility_blend * credibility
        if anomaly_risk >= 0.45:
            final *= max(0.10, 1 - 0.88 * anomaly_risk)
            penalties.append("material profile consistency anomalies")

        named_evidence = []
        for names in (embedding_names, vector_names, ranking_names, eval_names, python_names):
            for name in names:
                if name not in named_evidence:
                    named_evidence.append(name)

        return {
            "candidate_id": str(candidate.get("candidate_id", "")),
            "score": round(_bounded(final), 8),
            "fit_score": round(_bounded(fit), 6),
            "readiness_score": round(_bounded(readiness), 6),
            "credibility_score": round(_bounded(credibility), 6),
            "fit_components": {key: round(_bounded(value), 6) for key, value in fit_components.items()},
            "readiness_components": {
                key: round(_bounded(value), 6) for key, value in readiness_components.items()
            },
            "credibility_components": {
                key: round(_bounded(value), 6) for key, value in credibility_components.items()
            },
            "production_retrieval": production_retrieval,
            "career_evidence": {
                "embedding_entries": embedding_entries,
                "vector_entries": vector_entries,
                "ranking_entries": ranking_entries,
                "evaluation_entries": eval_entries,
                "python_entries": python_entries,
                "production_entries": production_entries,
                "ownership_entries": ownership_entries,
            },
            "named_skill_evidence": named_evidence,
            "penalties": penalties,
            "anomaly_risk": round(anomaly_risk, 6),
            "anomalies": anomalies,
            "_candidate": candidate,
        }

    def rank(self, repository: CandidateRepository, top_n: int = 100) -> list[dict[str, Any]]:
        heap: list[tuple[tuple[float, int], dict[str, Any]]] = []
        for candidate in repository.iter_candidates():
            result = self.score_candidate(candidate)
            id_number = int(result["candidate_id"].split("_")[-1])
            key = (result["score"], -id_number)
            item = (key, result)
            if len(heap) < top_n:
                heapq.heappush(heap, item)
            elif key > heap[0][0]:
                heapq.heapreplace(heap, item)

        ranked = [item[1] for item in heap]
        ranked.sort(key=lambda item: (-item["score"], item["candidate_id"]))
        for rank, result in enumerate(ranked, start=1):
            result["rank"] = rank
            result["reasoning"] = self._reasoning(result)
        return ranked

    @staticmethod
    def _reasoning(result: dict[str, Any]) -> str:
        candidate = result["_candidate"]
        profile = candidate.get("profile", {})
        signals = candidate.get("redrob_signals", {})
        years = float(profile.get("years_of_experience") or 0)
        title = str(profile.get("current_title", "candidate"))
        career = _career_entries(candidate)
        evidence_indexes = sorted(set(
            result["career_evidence"]["embedding_entries"]
            + result["career_evidence"]["vector_entries"]
            + result["career_evidence"]["ranking_entries"]
            + result["career_evidence"]["evaluation_entries"]
        ))
        first = f"{years:g} years; current {title}."
        if evidence_indexes:
            def evidence_quality(index: int) -> tuple[int, int]:
                description = str(career[index].get("description", ""))
                concept_count = sum(bool(pattern.search(description)) for pattern in (
                    EMBEDDING_RE, VECTOR_RE, RANKING_RE, EVALUATION_RE, PRODUCTION_RE,
                ))
                return concept_count, len(description)

            best_index = max(evidence_indexes, key=evidence_quality)
            entry = career[best_index]
            description = str(entry.get("description", ""))
            named_matches: list[str] = []
            for pattern in (
                EMBEDDING_RE, VECTOR_RE, RANKING_RE, EVALUATION_RE, PYTHON_RE,
            ):
                for match in pattern.finditer(description):
                    value = match.group(0)
                    if value.lower() not in {item.lower() for item in named_matches}:
                        named_matches.append(value)
            sentences = [
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+", description)
                if sentence.strip()
            ]
            quantified = [sentence for sentence in sentences if QUANTIFIED_RE.search(sentence)]
            impact_sentence = min(quantified, key=len) if quantified else ""
            if len(impact_sentence) > 125:
                clauses = [
                    clause.strip()
                    for clause in re.split(r"[;—–]", impact_sentence)
                    if QUANTIFIED_RE.search(clause)
                ]
                if clauses and len(min(clauses, key=len)) <= 150:
                    impact_sentence = min(clauses, key=len)
                else:
                    metric = QUANTIFIED_RE.search(impact_sentence)
                    assert metric is not None
                    start = max(0, metric.start() - 85)
                    end = min(len(impact_sentence), metric.end() + 55)
                    snippet = impact_sentence[start:end]
                    if start:
                        snippet = "..." + snippet.split(" ", 1)[-1]
                    if end < len(impact_sentence):
                        snippet = snippet.rsplit(" ", 1)[0] + "..."
                    impact_sentence = snippet
            if impact_sentence:
                impact_sentence = impact_sentence.rstrip(".")
            first = (
                f"Current {title} with {years:g} years; at "
                f"{entry.get('company', 'a prior employer')} as "
                f"{entry.get('title', 'an engineer')}, career evidence names "
                f"{', '.join(named_matches[:5]) or 'retrieval and evaluation'}"
                f"{'; ' + impact_sentence if impact_sentence else ''}."
            )
        elif result["named_skill_evidence"]:
            first = (
                f"{years:g} years; current {title}; profile lists "
                f"{', '.join(result['named_skill_evidence'][:3])}, "
                "but career corroboration is limited."
            )

        active = _date(signals.get("last_active_date"))
        active_days = (AS_OF_DATE - active).days if active else None
        response = float(signals.get("recruiter_response_rate") or 0)
        notice = int(signals.get("notice_period_days") or 0)
        concern = result["penalties"][0] if result["penalties"] else ""
        second_bits = [
            f"{notice}-day notice",
            f"{response:.0%} recruiter response rate",
        ]
        if active_days is not None:
            second_bits.append(f"active {max(0, active_days)} days ago")
        second = f"Redrob signals: {', '.join(second_bits)}."
        if concern:
            second = f"Concern: {concern}; {', '.join(second_bits)}."
        return f"{first} {second}"


def write_submission(results: list[dict[str, Any]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["candidate_id", "rank", "score", "reasoning"],
        )
        writer.writeheader()
        for result in results:
            writer.writerow({
                "candidate_id": result["candidate_id"],
                "rank": result["rank"],
                "score": f"{result['score']:.6f}",
                "reasoning": result["reasoning"],
            })


def write_audit(results: list[dict[str, Any]], output_path: str | Path) -> None:
    clean = []
    for result in results:
        item = {key: value for key, value in result.items() if key != "_candidate"}
        clean.append(item)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=True), encoding="utf-8")
