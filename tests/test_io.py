import csv
import json

from candidate_ranker.io import load_candidates, load_job, write_rankings


def test_schema_aliases_and_json_lists(tmp_path):
    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps([
            {
                "id": 42,
                "full_name": "Test Person",
                "job_title": "Data Engineer",
                "technical_skills": ["Python", "Spark"],
                "employment_history": [{"role": "Engineer", "years": 5}],
            }
        ]),
        encoding="utf-8",
    )

    rows = load_candidates(source)

    assert rows[0]["candidate_id"] == "42"
    assert rows[0]["title"] == "Data Engineer"
    assert rows[0]["skills"] == "Python; Spark"
    assert "role: Engineer" in rows[0]["experience"]


def test_load_job_json_and_write_output(tmp_path):
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps({"job_description": "Need Python"}), encoding="utf-8")
    assert load_job(job_path) == "Need Python"

    output = tmp_path / "ranked.csv"
    write_rankings([{
        "rank": 1,
        "candidate_id": "x",
        "candidate_name": "Example",
        "score": 88,
        "confidence": 0.9,
        "recommendation": "Strong match",
        "matched_required_skills": ["python", "sql"],
        "matched_preferred_skills": [],
        "missing_required_skills": [],
        "strengths": ["Relevant"],
        "concerns": [],
        "explanation": "Good fit.",
    }], output)

    with output.open(encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["matched_required_skills"] == "python; sql"
    assert row["rank"] == "1"
