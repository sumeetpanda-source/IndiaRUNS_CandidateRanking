import json

from candidate_ranker.challenge import RedrobChallengeRanker
from candidate_ranker.storage import IterableCandidateRepository, SQLiteCandidateRepository


def make_candidate(candidate_id, description, *, title="AI Engineer", skills=None, signals=None):
    return {
        "candidate_id": candidate_id,
        "profile": {
            "current_title": title,
            "summary": "",
            "years_of_experience": 7,
            "location": "Pune",
            "country": "India",
        },
        "career_history": [{
            "company": "ProductCo",
            "title": title,
            "start_date": "2020-01-01",
            "end_date": None,
            "duration_months": 77,
            "is_current": True,
            "industry": "Software",
            "description": description,
        }],
        "education": [],
        "skills": skills or [],
        "redrob_signals": {
            "profile_completeness_score": 90,
            "signup_date": "2024-01-01",
            "last_active_date": "2026-06-20",
            "open_to_work_flag": True,
            "recruiter_response_rate": 0.8,
            "avg_response_time_hours": 12,
            "skill_assessment_scores": {},
            "notice_period_days": 15,
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": 60,
            "applications_submitted_30d": 3,
            "interview_completion_rate": 0.9,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
            **(signals or {}),
        },
    }


def test_career_proof_beats_keyword_stuffed_skill_list():
    strong = make_candidate(
        "CAND_0000001",
        "Built and shipped a production semantic search service using Python embeddings "
        "and Qdrant. Evaluated ranking with NDCG, MRR, and online A/B tests.",
    )
    stuffed = make_candidate(
        "CAND_0000002",
        "Managed campaign calendars and social media budgets.",
        title="Marketing Manager",
        skills=[
            {"name": name, "proficiency": "expert", "endorsements": 50, "duration_months": 48}
            for name in ("Embeddings", "Qdrant", "Learning to Rank", "NDCG", "Python")
        ],
    )

    results = RedrobChallengeRanker().rank(
        IterableCandidateRepository([stuffed, strong]),
        top_n=2,
    )

    assert results[0]["candidate_id"] == "CAND_0000001"
    assert results[0]["fit_score"] > results[1]["fit_score"]
    assert any("AI keywords are not corroborated" in penalty for penalty in results[1]["penalties"])


def test_impossible_profile_is_detected_and_penalized():
    suspicious = make_candidate(
        "CAND_0000003",
        "Built production vector search with Pinecone and Python.",
        skills=[
            {"name": f"Expert Skill {index}", "proficiency": "expert", "endorsements": 0, "duration_months": 0}
            for index in range(5)
        ],
        signals={"signup_date": "2026-05-01", "last_active_date": "2025-01-01"},
    )

    result = RedrobChallengeRanker().score_candidate(suspicious)

    assert result["anomaly_risk"] >= 0.45
    assert "material profile consistency anomalies" in result["penalties"]


def test_reasoning_uses_source_company_and_named_evidence():
    candidate = make_candidate(
        "CAND_0000004",
        "Shipped a production hybrid search stack with BGE embeddings, FAISS, and "
        "NDCG evaluation; improved relevance by 18%.",
    )

    result = RedrobChallengeRanker().rank(
        IterableCandidateRepository([candidate]),
        top_n=1,
    )[0]

    assert "ProductCo" in result["reasoning"]
    assert "BGE" in result["reasoning"]
    assert "18%" in result["reasoning"]


def test_sqlite_repository_imports_and_reuses_jsonl(tmp_path):
    source = tmp_path / "candidates.jsonl"
    rows = [
        make_candidate("CAND_0000010", "Built Python services."),
        make_candidate("CAND_0000011", "Built ranking systems."),
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    repository = SQLiteCandidateRepository(tmp_path / "candidates.db")

    assert repository.import_jsonl(source) == 2
    assert repository.is_current(source)
    assert [row["candidate_id"] for row in repository.iter_candidates()] == [
        "CAND_0000010",
        "CAND_0000011",
    ]
    assert repository.import_jsonl(source) == 2
