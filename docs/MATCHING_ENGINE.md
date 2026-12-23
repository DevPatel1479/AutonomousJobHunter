# Candidate–Job Matching & Explainable Ranking Engine (Phase 2.3)

This document describes the deterministic, zero-external-AI matching engine implemented in Phase 2.3.

## 1. Architecture

The matching subsystem follows the same separation of concerns used across the repository:

| Module | Responsibility |
| --- | --- |
| `app/services/job_matching/config.py` | Central immutable configuration (`ALGORITHM_VERSION`, `MatchingWeights`, `MatchThresholds`, `DEFAULT_MATCHING_CONFIG`). |
| `app/services/job_matching/engine.py` | Pure deterministic scoring and explanation logic. Zero FastAPI, SQLAlchemy, network, or LLM dependencies. |
| `app/services/job_matching/service.py` | Orchestration layer: eager-loads `Candidate`, active `ResumeVersion`, and **only `APPROVED`** `CandidateMemory` records; evaluates bounded `Job` batches; persists `CandidateJobMatch` rows while skipping unchanged writes. |
| `app/models/candidate_job_match.py` | Persisted `candidate_job_matches` table with unique `(candidate_id, job_id)` constraint and `JSONB`/`JSON` explanation storage. |
| `app/schemas/match.py` | Pydantic request/response schemas (`MatchRunRequest`, `MatchRunSummaryResponse`, `CandidateJobMatchResponse`, `MatchExplanation`, `DimensionEvaluation`, `JobSummary`). |
| `app/api/routes/matches.py` | Authenticated REST endpoints mounted at `/api/jobs`. |

No OpenAI API, paid LLM service, embeddings, Sentence Transformers, GPU, Redis, or Celery is used.

## 2. Scoring Formula & Configuration

Each pair `(candidate, job)` is evaluated across six dimensions whose default maximum weights sum to `100`:

| Dimension | Default Weight | Signal Used |
| --- | ---: | --- |
| `skills` | `40` | Normalized skills + conservative alias map (e.g., `JS`↔`JavaScript`, `postgres`↔`PostgreSQL`, `k8s`↔`Kubernetes`). No false equivalences (`Java` ≠ `JavaScript`, `C` ≠ `C++`). |
| `experience` | `20` | Merged non-overlapping full-time experience years vs job `experience_min`/`experience_max`. Internships and freelance roles are **excluded** from full-time totals unless explicitly specified. |
| `relevance` | `15` | Deduplicated keyword overlap (60% job title overlap + 40% job description/skills overlap). Repeated keywords count once. |
| `location_work_mode` | `10` | Work mode (`remote`/`hybrid`/`onsite`) and location compatibility using **explicit** candidate preferences. |
| `education` | `10` | Degree level detection (`diploma` < `bachelor` < `master` < `doctorate`) when explicitly stated in both candidate and job data. |
| `employment_type` | `5` | Exact match against explicit candidate `preferred_employment_types`. |

### Handling Missing Information (Unknown vs Mismatch)

Missing information is **never** treated as a mismatch and is **never** awarded free positive credit:

- Any dimension lacking sufficient evidence from either the candidate or the job receives `status = "unknown"` and `score = None`.
- Let $A$ be the set of dimensions with non-null scores, $w_i$ the configured weight, $s_i \in [0, 100]$ the dimension score, and $W_{\text{total}} = \sum w_i = 100$:

$$\text{active\_weight} = \sum_{i \in A} w_i$$

$$\text{overall\_score} = \frac{\sum_{i \in A} s_i \cdot w_i}{\text{active\_weight}}$$

$$\text{completeness\_score} = \frac{\text{active\_weight}}{W_{\text{total}}} \times 100$$

$$\text{normalized\_weight}_i = \frac{w_i}{\text{active\_weight}} \times 100 \quad (i \in A)$$

- If `active_weight == 0`, then `overall_score = None`, `completeness_score = 0.0`, and `match_category = "insufficient_data"`.
- Remote jobs are **not** assumed suitable unless the candidate has an explicit approved `preferred_work_modes` preference including `remote`.
- Onsite/hybrid relocation is **not** assumed unless the candidate has an explicit approved `willing_to_relocate = yes/true` memory.

### Default Match Category Thresholds

| Category | Score Range |
| --- | --- |
| `strong_match` | `>= 80.00` |
| `good_match` | `65.00 – 79.99` |
| `moderate_match` | `45.00 – 64.99` |
| `low_match` | `< 45.00` |
| `insufficient_data` | `overall_score is None` (`completeness_score == 0.00`) |

All scores are explicitly documented in API responses as deterministic compatibility indicators — **not** probabilities of getting hired.

## 3. Data Provenance & Candidate Preferences

No columns were added to `candidates`. Existing `CandidateMemory` categories are reused strictly when `approval_status == "approved"`:

- `skills` — approved additional skills.
- `education` — approved education entries.
- `experience` — approved experience entries (`full_time_years` / `years_experience` supported as explicit numeric overrides).
- `professional_details` — `headline`, `summary` (fallbacks if not on `Candidate`/active resume).
- `location_preferences` — `preferred_locations`, `current_location`, `willing_to_relocate`.
- `career_preferences` — `desired_roles`, `preferred_work_modes`, `preferred_employment_types`.

`pending` and `rejected` memories are strictly excluded from scoring.

## 4. Database Schema

Additive Alembic migration `8719436fdc68` creates `candidate_job_matches`:

- `id` (`UUID`, PK)
- `candidate_id` (`UUID`, FK → `candidates.id`, `ON DELETE CASCADE`)
- `job_id` (`UUID`, FK → `jobs.id`, `ON DELETE CASCADE`)
- `overall_score` (`NUMERIC(5, 2)`, nullable, `CHECK` 0..100 or NULL)
- `match_category` (CHECK-constrained lowercase string enum)
- `completeness_score` (`NUMERIC(5, 2)`, non-null, `CHECK` 0..100)
- `dimension_scores` (`JSONB` on PostgreSQL, `JSON` elsewhere)
- `explanation` (`JSONB` on PostgreSQL, `JSON` elsewhere)
- `algorithm_version` (`VARCHAR(32)`, e.g. `deterministic_v1`)
- `created_at`, `updated_at` (`TIMESTAMPTZ`)
- Unique constraint: `uq_candidate_job_matches_candidate_job (candidate_id, job_id)`
- Composite indexes: `(candidate_id, overall_score)` and `(candidate_id, match_category)`

## 5. API Endpoints

All endpoints require Bearer JWT authentication and enforce candidate ownership:

| Method & Path | Purpose |
| --- | --- |
| `POST /api/jobs/matches/run` | Evaluates a bounded batch (`max_jobs` 1..200, optional `source_name`, optional `use_semantic` override) for the authenticated user's candidate. Rate-limited with `resume_processing_rate_limit`. |
| `GET /api/jobs/matches` | Paginated list (`limit` 1..100, `offset` >= 0) with `min_score`, `category`, and `sort_by` (`score_desc`, `score_asc`, `date_desc`), including hybrid scoring provenance fields. |
| `GET /api/jobs/matches/semantic-status` | Authenticated diagnostic returning local embedding model readiness without triggering downloads. |
| `GET /api/jobs/matches/{match_id}` | Single match detail; returns `403` for another user's match and `404` when missing. |
| `GET /api/jobs/{job_id}/match` | Returns existing match or computes/upgrades it (supports optional `?use_semantic=true|false`) for the authenticated candidate; `404` when the job does not exist. |

> **Phase 2.5 update:** Additive migration `d3ba2cb9da38` added provenance columns (`deterministic_score`, `semantic_score`, `scoring_method`, `hybrid_version`, `semantic_enabled`, `semantic_status`, `semantic_model_name`, `semantic_model_version`, `semantic_fallback_reason`) to `candidate_job_matches`. See [SEMANTIC_MATCHING.md](SEMANTIC_MATCHING.md) for hybrid scoring and evaluation results.

## 6. Example Evaluation

**Input:**
- Candidate: skills `["JS", "postgres", "Python"]`, experience `Jan 2021 - Jan 2025` (Backend Engineer, 4.0 yrs), education `B.Tech in Computer Science`, approved `preferred_work_modes: ["remote"]`, location `"Bengaluru, India"`.
- Job: title `"Senior Python Backend Engineer"`, required skills `["Python", "PostgreSQL", "Kubernetes"]`, experience `3–6 yrs`, work mode `remote`, location `"India, Anywhere"`, employment type `full_time`, description mentions `"Bachelor's degree"`.

**Result (illustrative):**
- `skills`: 2/3 matched (`66.67`, weight `40`) — matched `["Python", "PostgreSQL"]`, missing `["Kubernetes"]`.
- `experience`: 4.0 yrs fits 3–6 yrs (`100.0`, weight `20`).
- `relevance`: title & profile overlap (`~80`, weight `15`).
- `location_work_mode`: remote + India aligned (`100.0`, weight `10`).
- `education`: bachelor meets bachelor (`100.0`, weight `10`).
- `employment_type`: candidate preference unspecified → `unknown` (excluded from denominator).
- `completeness_score`: `95.00` (5 of 6 dimensions, 95/100 weight active).
- `overall_score`: weighted average normalized over `95.0` → `strong_match`.

## 7. Known Limitations

- Deterministic keyword and curated-alias matching cannot capture deep semantic equivalence (e.g., phrasing synonyms in unstructured job descriptions).
- Structured `required_skills` may be sparse for some external sources (like Jobicy); when absent, the `skills` dimension is cleanly marked `unknown` and excluded from the denominator.
- Degree requirements are detected via conservative regexes on job descriptions; complex alternatives (e.g., "Bachelor's or equivalent experience") are not fully parsed.
- `preferred_skills` is supported on `JobMatchInput` for future adapters, though the `jobs` table currently stores `required_skills` only.
- Matching runs synchronously in bounded batches (`<= 200` jobs per request).

## 8. Adding New Dimensions Safely

1. Add the field and default weight in `MatchingWeights` (`app/services/job_matching/config.py`) so total weight remains well-defined.
2. Implement a pure `_evaluate_<dimension>()` helper in `engine.py` that returns `status="unknown", score=None` whenever either side lacks reliable evidence.
3. Register the dimension inside `evaluate_candidate_job_match()` and bump `ALGORITHM_VERSION` so stale persisted rows refresh on the next matching run.
4. Add unit tests covering matched, partial, mismatch, unknown, and normalization behavior.
