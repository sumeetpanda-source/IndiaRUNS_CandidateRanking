# Redrob Intelligent Candidate Ranker

CPU-only, explainable top-100 ranking for the Redrob Senior AI Engineer role.
The system ranks career evidence above skill-list keywords, integrates Redrob
behavioral signals, detects inconsistent profiles, and produces the exact
challenge submission format.

## Reproduce

Python 3.10+ is the only runtime dependency. No network or GPU is used.

```powershell
python rank.py `
  --candidates "C:\path\to\candidates.jsonl" `
  --out submission.csv `
  --db data\candidates.db `
  --audit output\challenge_top100_audit.json
```

The first run imports the JSONL into a lossless local SQLite cache. Later runs
reuse it when the source path, size, and modification time are unchanged.

Validate the result with the organizer's script:

```powershell
python challenge_input\validate_submission.py submission.csv
```

Expected output: `Submission is valid.`

## What It Understands

The role is not a generic AI keyword match. The scorer looks for:

- production embeddings, vector/hybrid search, and ranking systems;
- NDCG/MRR/MAP, offline-online correlation, and A/B evaluation;
- recent hands-on Python/production coding;
- end-to-end shipping, product ownership, and product-company context;
- 5-9 years as a preference rather than a hard gate;
- LLM fine-tuning, learning-to-rank, HR-tech, scale, and open source;
- activity, recruiter response, notice period, location, relocation, and
  interview completion.

Career descriptions are decisive. Skills receive bounded credit based on
proficiency, duration, endorsements, and assessment scores, but cannot substitute
for shipped-work evidence.

## Ranking Model

Core fit:

| Component | Weight |
|---|---:|
| Retrieval/ranking depth | 24% |
| Production shipping | 19% |
| Evaluation rigor | 15% |
| Role identity and recent coding | 15% |
| Python engineering | 10% |
| Product ownership | 9% |
| Experience fit | 8% |

The shortlist blends 82% fit, 13% readiness, and 5% evidence credibility.
Explicit penalties cover consulting-only careers, pure research without
deployment, uncorroborated keyword stuffing, framework-only AI exposure,
CV/speech specialization without NLP/IR, stale coding evidence, and profile
anomalies.

## SQLite And Production

Local execution uses `SQLiteCandidateRepository` in
`src/candidate_ranker/storage.py`. It stores each source JSON object losslessly
and streams records during ranking, keeping memory bounded.

Production code depends only on the `CandidateRepository` protocol:

```python
class CandidateRepository(Protocol):
    def iter_candidates(self) -> Iterator[dict]: ...
    def count(self) -> int: ...
```

`ProductionCandidateRepository` is the explicit placeholder for Postgres,
Snowflake, BigQuery, object storage, or a feature store. Implement that adapter
with keyset pagination and secret-managed credentials; ranking logic remains
unchanged.

## Performance

Measured on the provided 100,000-candidate file:

- SQLite import: 3.7 seconds
- Cached ranking: 102 seconds
- End-to-end first run: approximately 106 seconds
- Peak constraints: CPU only, offline, comfortably within the five-minute limit

The SQLite database is ignored by Git and rebuilt from the supplied JSONL.

## Outputs

- `submission.csv`: validator-clean top 100 in required column order.
- `output/challenge_top100_audit.json`: component scores, evidence indices,
  behavioral subscores, penalties, and anomaly checks.
- `config/challenge_job_profile.json`: structured interpretation of the JD.
- `METHODOLOGY.md`: complete technical rationale and limitations.

## Tests

```powershell
$env:PYTHONPATH = "src"
pytest
```

The 18 tests cover keyword-stuffer resistance, career-evidence ranking,
honeypot signals, source-grounded reasoning, SQLite reuse, behavior tie-breaks,
constraints, fairness invariance, parsing, determinism, and output formatting.

## Challenge Data

The supplied specifications and small fixtures are under `challenge_input/`.
The 487 MB `candidates.jsonl` is intentionally not copied into Git; pass its
local path to `rank.py`.

## Responsible Use

This is ranking support, not an autonomous hiring decision. Protected attributes
are not scored. Employer names are used only to apply the JD's explicit
consulting-only constraint, never as a general prestige feature. Popularity
signals such as profile views and connection count are excluded to avoid
feedback loops.
