"""Schema-flexible input and deterministic output handling."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

ALIASES = {
    "candidate_id": ("candidate_id", "id", "candidateid", "applicant_id", "profile_id"),
    "name": ("name", "candidate_name", "full_name", "fullname"),
    "title": ("current_title", "title", "job_title", "headline", "designation"),
    "summary": ("summary", "profile", "about", "objective", "bio"),
    "skills": ("skills", "skill_set", "technical_skills", "competencies"),
    "experience": ("experience", "work_experience", "employment_history", "work_history"),
    "years_experience": ("years_experience", "experience_years", "total_experience", "years"),
    "education": ("education", "degree", "academic_background", "qualification"),
    "location": ("location", "city", "current_location", "address"),
    "projects": ("projects", "project_experience", "achievements"),
    "certifications": ("certifications", "certificates"),
    "industry": ("industry", "industries", "domain", "sector", "vertical"),
    "current_company": ("current_company", "company", "employer", "organization"),
    "languages": ("languages", "spoken_languages", "language_skills"),
    "work_mode": ("work_mode", "remote_preference", "work_preference", "remote_status"),
    "availability": ("availability", "notice_period", "available_from", "start_date"),
    "work_authorization": ("work_authorization", "visa_status", "authorized_to_work"),
    "open_to_work": ("open_to_work", "actively_looking", "job_search_status"),
    "last_active_at": ("last_active_at", "last_active", "last_seen", "activity_date"),
    "last_active_days": ("last_active_days", "days_since_active", "recency_days"),
    "response_rate": ("response_rate", "reply_rate", "recruiter_response_rate"),
    "profile_completeness": (
        "profile_completeness", "profile_completion", "completeness_score",
    ),
    "activity": ("activity", "activity_signals", "engagement", "behavioral_signals"),
}

SENSITIVE_COLUMNS = {
    "age", "date_of_birth", "dob", "gender", "sex", "race", "ethnicity", "religion",
    "marital_status", "disability", "nationality", "photo", "name", "candidate_name",
    "full_name", "email", "phone", "address",
}


def _rows_from_path(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("candidates", "data", "records", "items"):
                if isinstance(data.get(key), list):
                    return data[key]
        if isinstance(data, list):
            return data
    raise ValueError(f"Unsupported candidate input: {path}. Use CSV, JSON, or JSONL.")


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(_stringify(item) for item in value)
    if isinstance(value, dict):
        return "; ".join(f"{key}: {_stringify(item)}" for key, item in value.items())
    return str(value).strip()


def load_candidates(path: str | Path) -> list[dict[str, Any]]:
    rows = _rows_from_path(Path(path))
    normalized: list[dict[str, Any]] = []
    for index, original in enumerate(rows, start=1):
        lower = {str(key).strip().lower(): value for key, value in original.items()}
        record: dict[str, Any] = {"_original": original}
        for target, aliases in ALIASES.items():
            record[target] = next((_stringify(lower[a]) for a in aliases if a in lower), "")
        if not record["candidate_id"]:
            record["candidate_id"] = str(index)
        normalized.append(record)
    return normalized


def load_job(path: str | Path) -> str:
    file_path = Path(path)
    if file_path.suffix.lower() in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(data, str):
            return data
        for key in ("description", "job_description", "text", "job"):
            if key in data:
                return _stringify(data[key])
    raise ValueError(f"Unsupported job input: {path}. Use TXT, MD, or JSON.")


def write_rankings(results: list[dict[str, Any]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "rank", "candidate_id", "candidate_name", "score", "fit_score",
        "readiness_score", "confidence",
        "recommendation", "matched_required_skills", "matched_preferred_skills",
        "missing_required_skills", "matched_capabilities", "strengths", "concerns",
        "activity_reasons", "evidence_snippets", "explanation",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({
                key: "; ".join(result[key]) if isinstance(result.get(key), list) else result.get(key, "")
                for key in fields
            })


def write_explanations(results: list[dict[str, Any]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=True), encoding="utf-8")


def write_job_profile(profile: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2, ensure_ascii=True), encoding="utf-8")
