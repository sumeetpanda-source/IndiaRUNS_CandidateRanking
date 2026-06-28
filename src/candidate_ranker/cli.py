"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path
from time import perf_counter

from .io import load_candidates, load_job, write_explanations, write_job_profile, write_rankings
from .ranker import CandidateRanker, job_profile_as_dict, parse_job


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rank-candidates",
        description="Rank candidates against a job description with evidence-backed explanations.",
    )
    parser.add_argument("--candidates", required=True, help="Candidate CSV, JSON, or JSONL file")
    parser.add_argument("--job", required=True, help="Job description TXT, MD, or JSON file")
    parser.add_argument("--output", required=True, help="Ranked CSV output path")
    parser.add_argument("--details", help="Optional detailed JSON explanation output path")
    parser.add_argument("--job-profile", help="Optional parsed job profile JSON output path")
    parser.add_argument("--top", type=int, default=0, help="Return only the top N (0 means all)")
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        help="Reference date for activity recency in YYYY-MM-DD format (default: today)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        started = perf_counter()
        candidates = load_candidates(args.candidates)
        job = load_job(args.job)
        results = CandidateRanker(as_of_date=args.as_of).rank(candidates, job)
        if args.top > 0:
            results = results[:args.top]
        write_rankings(results, args.output)
        if args.details:
            write_explanations(results, args.details)
        if args.job_profile:
            write_job_profile(job_profile_as_dict(parse_job(job)), args.job_profile)
        elapsed = max(perf_counter() - started, 1e-9)
        print(
            f"Ranked {len(results)} candidates in {elapsed:.3f}s "
            f"({len(results) / elapsed:,.0f}/s) -> {Path(args.output).resolve()}"
        )
        return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
