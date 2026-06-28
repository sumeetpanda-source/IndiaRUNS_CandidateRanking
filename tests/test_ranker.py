from copy import deepcopy
from datetime import date

from candidate_ranker.ranker import CandidateRanker, parse_job


JOB = """Job Title: Senior Machine Learning Engineer
Required: 5+ years of experience with Python, machine learning, NLP, AWS, Docker,
and REST API development.
PyTorch is preferred. Kubernetes and LLM experience are nice to have.
A bachelor's degree is preferred.
"""


def candidate(candidate_id, title, skills, years, summary="", **extra):
    return {
        "candidate_id": candidate_id,
        "name": extra.pop("name", f"Person {candidate_id}"),
        "title": title,
        "skills": skills,
        "years_experience": str(years),
        "summary": summary,
        "experience": extra.pop("experience", f"{years} years of relevant experience"),
        "education": extra.pop("education", "BS Computer Science"),
        "projects": extra.pop("projects", ""),
        "certifications": "",
        **extra,
    }


def test_complete_relevant_candidate_ranks_first():
    strong = candidate(
        "strong",
        "Senior Machine Learning Engineer",
        "Python, machine learning, NLP, AWS, Docker, REST API, PyTorch, Kubernetes, LLM",
        7,
        "Production language models, evaluation, monitoring, and mentoring",
    )
    keyword_stuffed_but_junior = candidate(
        "junior",
        "Junior Software Developer",
        "Python, machine learning, NLP, AWS, Docker, REST API, PyTorch, Kubernetes, LLM",
        1,
        "Read about all required technologies",
    )
    adjacent = candidate(
        "adjacent",
        "Cloud Platform Engineer",
        "AWS, Docker, Kubernetes, REST API, Go, Terraform",
        8,
        "Operates production platforms",
    )

    results = CandidateRanker().rank([adjacent, keyword_stuffed_but_junior, strong], JOB)

    assert results[0]["candidate_id"] == "strong"
    assert results[0]["recommendation"] == "Strong match"
    assert results[0]["component_scores"]["experience"] > results[1]["component_scores"]["experience"]


def test_related_cloud_skill_gets_partial_credit_but_is_explainable():
    profile = candidate(
        "azure",
        "Machine Learning Engineer",
        "Python, machine learning, NLP, Azure, Docker, REST API",
        6,
    )
    result = CandidateRanker().rank([profile], JOB)[0]

    assert "aws via azure" in result["transferable_skill_matches"]
    assert "aws" not in result["missing_required_skills"]
    assert result["component_scores"]["skills"] < 100


def test_name_and_sensitive_attributes_do_not_change_score():
    original = candidate(
        "same",
        "Machine Learning Engineer",
        "Python, machine learning, NLP, AWS, Docker, REST API",
        6,
        name="Alex",
        gender="X",
        age="24",
    )
    modified = deepcopy(original)
    modified.update(name="Completely Different Name", gender="Y", age="63", religion="Z")

    first = CandidateRanker().rank([original], JOB)[0]
    second = CandidateRanker().rank([modified], JOB)[0]

    assert first["score"] == second["score"]
    assert first["component_scores"] == second["component_scores"]
    assert first["audit"]["sensitive_attributes_used"] is False


def test_sensitive_language_in_narrative_does_not_affect_similarity():
    first_profile = candidate(
        "same",
        "Backend Engineer",
        "Python, Docker",
        5,
        summary="Female, age 24, Hindu",
    )
    second_profile = deepcopy(first_profile)
    second_profile["summary"] = "Male, age 63, Christian"

    first = CandidateRanker().rank([first_profile], JOB)[0]
    second = CandidateRanker().rank([second_profile], JOB)[0]

    assert first["score"] == second["score"]
    assert first["evidence_terms"] == second["evidence_terms"]


def test_results_are_deterministic_and_ties_use_candidate_id():
    a = candidate("002", "Backend Engineer", "Python, Docker", 4)
    b = candidate("001", "Backend Engineer", "Python, Docker", 4)

    first = CandidateRanker().rank([a, b], JOB)
    second = CandidateRanker().rank([b, a], JOB)

    assert [item["candidate_id"] for item in first] == ["001", "002"]
    assert first == second


def test_job_parser_separates_required_and_preferred_skills():
    profile = parse_job(JOB)

    assert {"python", "machine_learning", "nlp", "aws", "docker", "rest_api"} <= profile.required_skills
    assert {"pytorch", "kubernetes", "llm"} <= profile.preferred_skills
    assert profile.min_years == 5
    assert profile.degree_preferred


def test_job_parser_respects_standalone_section_headings():
    profile = parse_job(
        """Job Title: Backend Engineer
Required:
- Python and REST API development
Preferred:
- Kubernetes
- Strong communication and mentoring
"""
    )

    assert {"python", "rest_api"} <= profile.required_skills
    assert {"kubernetes", "communication", "leadership"} <= profile.preferred_skills
    assert "communication" not in profile.required_skills


def test_incidental_stack_mentions_do_not_become_hard_requirements():
    profile = parse_job(
        """Job Title: Backend Engineer
Required:
- Python and REST API development
The wider platform also uses Redis.
"""
    )

    assert {"python", "rest_api"} <= profile.required_skills
    assert "redis" in profile.preferred_skills
    assert "redis" not in profile.required_skills


def test_capability_paraphrases_are_matched_beyond_keywords():
    job = """Job Title: Machine Learning Engineer
Build production NLP systems, create an evaluation framework, and monitor model quality.
Required: Python and machine learning.
"""
    profile_data = candidate(
        "capable",
        "Machine Learning Engineer",
        "Python, machine learning",
        5,
        summary="Operationalized language models with offline evaluation and drift detection",
    )

    result = CandidateRanker().rank([profile_data], job)[0]

    assert {"production_delivery", "model_evaluation", "model_monitoring"} <= set(
        result["matched_capabilities"]
    )
    assert result["component_scores"]["capability_alignment"] == 100


def test_activity_breaks_close_fit_ties_without_changing_fit():
    recently_active = candidate(
        "active",
        "Machine Learning Engineer",
        "Python, machine learning, NLP, AWS, Docker, REST API",
        6,
        last_active_days="1",
        response_rate="90%",
        profile_completeness="95%",
        open_to_work="yes",
    )
    stale = deepcopy(recently_active)
    stale.update(
        candidate_id="stale",
        last_active_days="240",
        response_rate="10%",
        open_to_work="no",
    )

    results = CandidateRanker(as_of_date=date(2026, 6, 28)).rank([stale, recently_active], JOB)

    assert results[0]["candidate_id"] == "active"
    assert results[0]["fit_score"] == results[1]["fit_score"]
    assert results[0]["readiness_score"] > results[1]["readiness_score"]


def test_activity_cannot_rescue_a_materially_weaker_candidate():
    qualified = candidate(
        "qualified",
        "Senior Machine Learning Engineer",
        "Python, machine learning, NLP, AWS, Docker, REST API, PyTorch, Kubernetes, LLM",
        7,
        summary="Built production language systems and model evaluation",
        last_active_days="180",
        response_rate="10%",
        open_to_work="no",
    )
    active_but_weak = candidate(
        "weak",
        "Junior Analyst",
        "Excel",
        1,
        last_active_days="0",
        response_rate="100%",
        open_to_work="yes",
    )

    results = CandidateRanker(as_of_date=date(2026, 6, 28)).rank([active_but_weak, qualified], JOB)

    assert results[0]["candidate_id"] == "qualified"
    assert results[0]["fit_score"] > results[1]["fit_score"]


def test_explicit_work_constraints_are_visible_and_penalized():
    job = """Job Title: Backend Engineer
This is an onsite role. Candidates must be authorized to work in India.
Required: Python and REST API development.
"""
    profile_data = candidate(
        "remote",
        "Backend Engineer",
        "Python, REST API",
        6,
        work_mode="remote only",
        work_authorization="no",
    )

    result = CandidateRanker().rank([profile_data], job)[0]

    assert result["recommendation"] == "Constraint review"
    assert result["audit"]["constraint_penalty"] > 0
    assert len(result["concerns"]) >= 2
