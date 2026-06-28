#!/usr/bin/env python3
"""Single-command entry point for the Redrob challenge submission."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from candidate_ranker.challenge import RedrobChallengeRanker, write_audit, write_submission
from candidate_ranker.storage import SQLiteCandidateRepository


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, help="Source candidates.jsonl or .jsonl.gz")
    parser.add_argument("--out", required=True, help="Submission CSV path")
    parser.add_argument("--db", default="data/candidates.db", help="Local SQLite cache")
    parser.add_argument("--audit", default="", help="Optional detailed top-100 JSON audit")
    parser.add_argument("--rebuild-db", action="store_true", help="Force source re-import")
    args = parser.parse_args()

    started = perf_counter()
    repository = SQLiteCandidateRepository(args.db)
    imported = repository.import_jsonl(args.candidates, force=args.rebuild_db)
    import_elapsed = perf_counter() - started

    rank_started = perf_counter()
    results = RedrobChallengeRanker().rank(repository, top_n=100)
    rank_elapsed = perf_counter() - rank_started
    if len(results) != 100:
        raise RuntimeError(f"Expected 100 ranked candidates, found {len(results)}")

    write_submission(results, args.out)
    if args.audit:
        write_audit(results, args.audit)
    total = perf_counter() - started
    print(
        f"candidates={imported:,} import={import_elapsed:.2f}s "
        f"rank={rank_elapsed:.2f}s total={total:.2f}s output={Path(args.out).resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
