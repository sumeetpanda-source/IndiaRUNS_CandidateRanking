# Methodology

## 1. Objective

Rank exactly 100 candidates for Redrob's founding-team Senior AI Engineer role.
The hidden evaluation emphasizes top-10 quality, so the model is deliberately
selective: production retrieval, ranking, and evaluation evidence matter far
more than broad AI vocabulary.

The implementation is offline, CPU-only, deterministic, and reproducible under
the five-minute/16 GB constraints.

## 2. Job Interpretation

The JD was translated into `config/challenge_job_profile.json`. Its actual
requirements are:

1. Embeddings-based retrieval deployed to real users.
2. Vector databases or hybrid search operated in production.
3. Strong Python and recent hands-on production coding.
4. Rigorous ranking evaluation: NDCG, MRR, MAP, offline-online correlation, or
   A/B testing.
5. Product-engineering judgment: ship, measure, iterate, and own outcomes.

The 5-9 year range is soft. Preferred evidence includes learning-to-rank, LLM
fine-tuning, HR-tech/marketplace context, distributed systems, and open source.

The JD explicitly disfavors pure research without deployment, recent
LangChain-only exposure, consulting-only careers, stale hands-on coding, and
CV/speech/robotics specialization without NLP or information retrieval.

## 3. Local Data Architecture

`rank.py` fingerprints the input JSONL and imports it into SQLite:

```text
candidates(candidate_id TEXT PRIMARY KEY, payload TEXT)
metadata(key TEXT PRIMARY KEY, value TEXT)
```

The original JSON payload is stored losslessly. SQLite is a local cache and
iteration boundary, not a feature-destroying flattening step. Repeated runs skip
import when the fingerprint is unchanged.

The scorer accepts a `CandidateRepository` protocol. A production adapter can
use Postgres, Snowflake, BigQuery, S3, or a feature store with keyset pagination.
The included `ProductionCandidateRepository` intentionally contains no
credentials or vendor dependency.

## 4. Evidence Extraction

Each career entry is analyzed independently for:

- embeddings and semantic/dense retrieval;
- Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS, or
  generic vector/hybrid search;
- ranking, recommendation, learning-to-rank, and information retrieval;
- NDCG, MRR, MAP, relevance metrics, offline evaluation, and A/B testing;
- production deployment, serving, scale, latency, monitoring, and drift;
- Python engineering, ownership, quantified impact, and product collaboration.

Career-history matches receive full evidence credit. Skill-list matches receive
bounded credit based on proficiency, duration, endorsements, and Redrob
assessment scores. A candidate with many AI skills but no corroborating career
entry is capped and explicitly labeled as uncorroborated.

## 5. Fit Score

| Component | Weight | Purpose |
|---|---:|---|
| Retrieval depth | 24% | Embeddings + vector/hybrid search + ranking |
| Production shipping | 19% | Real deployment and production retrieval |
| Evaluation rigor | 15% | Ranking metrics and online/offline validation |
| Role/recent coding | 15% | Technical role and current hands-on work |
| Python engineering | 10% | Python evidenced in work or trusted skills |
| Product ownership | 9% | Product environment and end-to-end ownership |
| Experience fit | 8% | Soft preference for 5-9 years |

Penalty/cap logic encodes JD disqualifiers. In particular, lack of production
retrieval caps fit, while skill stuffing cannot be rescued by a perfect skills
array.

## 6. Behavioral And Logistics Score

Readiness uses:

- activity recency;
- open-to-work status;
- recruiter response rate and response time;
- notice period;
- recent applications;
- interview completion;
- Pune/Noida/Tier-1 location or willingness to relocate.

The shortlist score is:

```text
0.82 * fit + 0.13 * readiness + 0.05 * credibility
```

Behavior can reorder close technical matches but cannot promote a poor technical
profile into the shortlist. Profile views, search appearances, connection count,
and recruiter saves are excluded because they can create popularity feedback
loops.

## 7. Credibility And Honeypots

Credibility combines assessment evidence, GitHub/external validation, profile
completeness, verification, and internal consistency.

Anomaly checks include:

- stated career duration versus start/end dates;
- future roles or activity;
- current roles with end dates and past roles without end dates;
- materially overlapping full-time roles;
- multiple expert skills with negligible duration;
- skill durations exceeding total career length;
- activity occurring before platform signup.

Material anomalies sharply reduce the final score. None of the current top 100
has an anomaly risk at or above the material threshold.

## 8. Explainability

Every submission reason is built from the source candidate only. It names:

- current title and total experience;
- the company/role containing the strongest evidence;
- exact technologies or metrics found in that career description;
- a quantified source outcome when available;
- notice period, recruiter response rate, and activity recency;
- the leading concern when a penalty applies.

The detailed audit JSON preserves all component scores, evidence-entry indices,
penalties, readiness components, credibility components, and anomaly findings.

## 9. Performance

On the supplied 100,000-candidate JSONL:

- one-time SQLite import: 3.7 seconds;
- cached ranking: 102 seconds;
- no network, GPU, hosted model, or precomputation;
- top-100 memory is bounded with a heap rather than storing all scored results.

The implementation uses literal concept indexes and scans each career entry
once. Deterministic ties resolve by candidate ID ascending.

## 10. Validation

The generated `submission.csv` passes the supplied
`challenge_input/validate_submission.py` and contains:

- exactly 100 data rows;
- columns `candidate_id,rank,score,reasoning` in order;
- ranks 1-100 exactly once;
- unique IDs present in the SQLite source;
- monotonically non-increasing scores;
- source-grounded, non-empty reasoning.

## 11. Limitations

- The ontology is English and tailored to this released JD.
- Company classification follows the JD's explicit consulting-only rule and
  should not be reused as a general prestige feature.
- Date checks cannot detect every impossible company-history claim without an
  external company-founding dataset, which is unavailable offline.
- Scores are ranking utilities, not probabilities of job performance.
- Human review remains necessary before any hiring decision.
