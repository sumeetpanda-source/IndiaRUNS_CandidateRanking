"""Reproducible throughput benchmark using the bundled sample schema."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from candidate_ranker.io import load_candidates, load_job
from candidate_ranker.ranker import CandidateRanker

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10_000)
    args = parser.parse_args()
    if args.count < 1:
        raise SystemExit("--count must be positive")

    base = load_candidates(ROOT / "examples" / "candidates.csv")
    candidates = []
    for index in range(args.count):
        candidate = dict(base[index % len(base)])
        candidate["candidate_id"] = f"BENCH-{index:07d}"
        candidates.append(candidate)

    job = load_job(ROOT / "examples" / "job_description.txt")
    started = perf_counter()
    results = CandidateRanker().rank(candidates, job)
    elapsed = perf_counter() - started
    print(
        f"ranked={len(results):,} elapsed={elapsed:.3f}s "
        f"throughput={len(results) / elapsed:,.0f} candidates/s"
    )


if __name__ == "__main__":
    main()
