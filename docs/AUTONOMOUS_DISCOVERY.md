# Resume-Driven Autonomous Internet Job Discovery (Phase 2.6)

Phase 2.6 transforms AutonomousJobHunter from single-source manual fetching into a modular, resume-driven, multi-source discovery engine wired directly into the existing hybrid matching pipeline.

## 1. End-to-End Workflow

```text
Resume upload/process  ──►  CandidateIntelligenceProfile + Approved CandidateMemory
        │
        ▼ (non-blocking durable task queued AFTER commit)
CandidateDiscoveryTask  ◄──  Manual (`POST /api/jobs/discovery/start`)
        │               ◄──  Scheduled (DB-backed recurring, default 24h)
        ▼
search_planner.py (skills evidence classification + diversified queries + assumptions)
        ▼
Multi-source execution (bounded concurrency & caps):
  • Greenhouse public Job Board API (`boards-api.greenhouse.io`)
  • Lever public Postings API (`api.lever.co`)
  • Jobicy public API (optional, backward compatible)
  • Optional self-hosted SearXNG JSON provider (`DISCOVERY_SEARXNG_BASE_URL`)
        ▼
page_fetcher.py (SSRF/HTTPS/redirect/size guards) ─► job_extractor.py (JSON-LD → HTML meta)
        ▼
job_verifier.py (expiry, scam claims, prompt injection, cross-domain redirect)
        ▼
ingestion.py (deduplication + non-destructive merge)
        ▼
job_matching/service.py (deterministic + optional local BGE semantic hybrid matching)
        ▼
GET /api/jobs/recommended (personalized feed with match provenance & freshness)
```

## 2. Source Providers & Honest Internet Scope

- **Greenhouse** (`sources/greenhouse.py`) — official public read-only JSON API, zero API key required.
- **Lever** (`sources/lever.co` → `api.lever.co`) — official public read-only JSON API, zero API key required.
- **Jobicy** (`sources/jobicy.py`) — retained as one optional source alongside ATS boards.
- **SearXNG** (`sources/searxng.py`) — optional open-source meta-search JSON API; disabled by default until an operator configures an HTTPS instance (`DISCOVERY_SEARXNG_BASE_URL`). We intentionally **do not** scrape commercial search-engine HTML against terms of service.

## 3. Extraction Priority & Local LLM Policy

Deterministic extraction runs first with zero JS execution (`html.parser`):
1. JSON-LD `JobPosting` structured data (confidence `0.78–0.92`).
2. Public ATS structured JSON responses (Greenhouse / Lever / Jobicy).
3. HTML metadata (`og:title`, `og:site_name`, `og:description`, confidence `0.62`).

Because this development laptop has `7.62 GB` total RAM (`~0.93 GB` free while running `BGE-small`), **no local LLM / Ollama model is loaded or downloaded automatically**. Missing fields (`salary`, `experience`, `published_at`) remain missing — never invented.

## 4. Verification Statuses

`job_verifier.py` assigns explicit `JobVerificationStatus` values:
- `verified` — credible ATS/description + extraction confidence >= `0.75` + valid HTTPS URL.
- `extracted` — valid job data with moderate extraction confidence (`0.50–0.74`).
- `needs_review` — prompt-injection pattern detected, cross-domain redirect, or insecure/incomplete URL.
- `expired` — `validThrough` / `expires_at` is in the past.
- `rejected` — missing identifiable job data or suspicious payment/fee scam claims.

## 5. Discovery Modes

1. **Immediate** — `POST /api/candidates/{id}/resumes/process` queues a durable `CandidateDiscoveryTask` *after* resume commit (`DISCOVERY_IMMEDIATE_ENABLED=true`). Zero network calls run inside the upload DB transaction.
2. **Manual** — `POST /api/jobs/discovery/start` (rate-limited, duplicate-run protected by partial unique index `uq_candidate_discovery_active_task`).
3. **Scheduled** — `scheduler.py` identifies due active candidates using `next_scheduled_at` (default `24h`, capped by `DISCOVERY_MAX_SCHEDULED_CANDIDATES`). `DISCOVERY_SCHEDULER_ENABLED=false` by default; no Redis/Celery required. Note: scheduled discovery only fires while the application process is running.

## 6. Database Migration

Additive migration `1e8e864e0638` creates `candidate_discovery_tasks`:
- Partial unique index `uq_candidate_discovery_active_task` on `candidate_id` where `status IN ('queued', 'running')` (supported on PostgreSQL and SQLite).
- Foreign keys: `candidate_id -> candidates.id (CASCADE)`, `resume_version_id -> resume_versions.id (SET NULL)`.
- Tracks `planned_queries`, `sources_used`, `assumptions`, counters, `error_summary`, `next_scheduled_at`, and `worker_id`.

## 7. API Endpoints

| Method & Path | Purpose |
| --- | --- |
| `GET /api/jobs/discovery/queries` | Preview explainable resume-driven search plan, skill classification, and assumptions |
| `POST /api/jobs/discovery/start` | Trigger bounded manual discovery (duplicate-run protected, rate-limited) |
| `GET /api/jobs/discovery/status` | Latest task status, active flag, and schedule settings |
| `GET /api/jobs/discovery/tasks` | Candidate-scoped discovery task history (paginated) |
| `POST /api/jobs/discovery/preferences` | Save explicit approved preferences as `CandidateMemory` (`USER_INPUT`, `APPROVED`) |
| `GET /api/jobs/recommended` | Personalized feed combining `Job`, hybrid match score, provenance, freshness, and application URL |

## 8. Security & Untrusted-Content Protections

- HTTPS-only outbound fetches; rejects embedded credentials, `localhost`, `.local`, `.internal`, and private/loopback/link-local/multicast/reserved IPs.
- Manual redirect validation on every hop (`max_redirects=3`).
- Strict content-type allowlist (`text/html`, `application/xhtml+xml`, `text/plain`) and `2 MiB` byte cap for fetched pages.
- No JavaScript execution; strips `<script>`, `<style>`, `<noscript>`, `<svg>`.
- Detects prompt-injection phrases and flags postings as `needs_review` instead of trusting embedded instructions.
- Resume contents are never sent to search providers or written to logs.
- Residual SSRF note: `httpx` performs its own TCP DNS resolution after `resolve_and_validate_host()`, so full zero-window DNS-rebinding immunity requires a pinning socket connector or egress proxy in production.

## 9. Real Multi-Source Live Smoke Test & Findings
Executed against real public endpoints (`greenhouse/gitlab`, `lever/palantir`, `jobicy`) with an isolated in-memory DB:
- **Duration:** `8,444.8 ms`
- **Results:** `status=partial`, `fetched=240`, `verified=10`, `matched=10`, `failed=1`
- **Greenhouse (`gitlab`):** discovered and ranked real backend roles highest (e.g., *Intermediate Backend Engineer (Python), AI Platform: Evaluations @ Gitlab*, `score=59.03`).
- **Jobicy:** discovered real remote roles alongside Greenhouse (e.g., *Staff Software Engineer, Builder Platform @ Temporal Technologies*).
- **Lever (`palantir`):** Phase 2.6 hit the `5 MiB` response-size guard on the unpaginated full dump. **Fixed in Phase 2.7:** `LeverPostingsAdapter` now uses official `limit`/`skip` pagination while keeping the `5 MiB` cap intact.

## 10. Phase 2.7 Additions: Web Search, Company/ATS Discovery & Scheduler Reliability
- **Company & Career Page Discovery (`company_discovery.py` + `DiscoveredCompany` table, migration `d9b2a69d1311`):** Classifies search hits (`ats_board`, `job_listing`, `career_page`, `search_page`, `unrelated`), extracts company identity conservatively, scans career pages for embedded ATS links, and deduplicates strictly by `(ats_platform, ats_board_id)` or exact `(normalized_name, official_website)` — never merging merely similar names.
- **Automatic ATS Identifier Discovery (`ats_discovery.py`):** Extracts `boards.greenhouse.io/{board}`, `job-boards.greenhouse.io/{board}`, and `jobs.lever.co/{company}`, rejects reserved slugs, verifies against official public ATS endpoints, and registers verified boards in `source_registry.py` for reuse.
- **Upgraded SearXNG Provider (`sources/searxng.py`):** Supports `pageno`, `language`, `categories`, `engine` metadata, retrieval timestamp, and `check_health()`. See [SEARXNG_SETUP.md](SEARXNG_SETUP.md). When unconfigured, `GET /api/jobs/discovery/capabilities` explicitly reports `general_web_search_configured: false`.
- **Scheduler Hardening (`scheduler.py`):** Atomic SQL `UPDATE ... WHERE status='queued'` worker claiming, stale-task recovery (`heartbeat_at`/`started_at` timeout), bounded retries (`max_attempts=3`) with exponential backoff (`retry_after_at`), and permanent-failure termination.
- **New Read-Only Catalog Endpoints (`discovery_catalog.py`):**
  - `GET /api/jobs/discovery/capabilities` (`?check_provider=true` probes SearXNG)
  - `GET /api/jobs/discovery/companies`
  - `GET /api/jobs/discovery/ats-boards`
- **Status Summary:**
  - *Implemented & unit-tested:* SearXNG provider, company discovery, ATS identifier discovery/verification, Lever `limit`/`skip` pagination, scheduler claiming/retries/stale recovery, capabilities/catalog APIs.
  - *Requires external configuration:* General web search (`DISCOVERY_SEARXNG_BASE_URL`).
  - *Verified live:* Greenhouse (`gitlab`), Lever (paginated check), Jobicy. Live general web search is **not** claimed verified until a SearXNG instance is configured.

## 11. Phase 2.8 Operational Validation Results
Executed on `Intel Core i5-8350U`, `7.62 GB` RAM (`0.69 GB` free), `Docker`: **not installed**, `DISCOVERY_SEARXNG_BASE_URL`: **not configured**.
- **Full live ATS/API pipeline** (real PDF resume → extraction → search planning → `greenhouse/gitlab`, paginated `lever/palantir`, `jobicy` → deterministic + offline `BAAI/bge-small-en-v1.5` hybrid matching → `/api/jobs/recommended`):
  - `POST /api/candidates/{id}/resumes/process`: `201`, `486.6 ms`, `15` pending memories proposed, immediate discovery task queued after commit.
  - `GET /api/jobs/discovery/queries`: `200`, `154.1 ms`, `6` explainable queries generated.
  - Live multi-source discovery: **`status=completed`, `36,131.4 ms`, `sources=['greenhouse', 'jobicy', 'lever']`, `raw_fetched=492`, `verified_persisted=15`, `matched=15`, `failed=0`**.
  - Hybrid matching (`use_semantic=true`, offline `.model_cache`): `semantic_status="available"`, `semantic_used_count=5` (10 hard-constraint mismatches blocked from semantic override!).
  - **Ranking improvement observed:** *Intermediate Backend Engineer (Python), AI Platform: Evaluations @ Gitlab* rose from **#3 deterministic (`71.59`)** to **#1 hybrid (`71.87`, `sem=73.01`, `raw_cos=0.7420`, `align=supports`)**.
  - Cold model load: `89,805 ms`; 15-job batch inference + persist: `~12,942 ms`; recommended feed read: `56.8 ms`; Python `tracemalloc` peak: `362.1 MB` (excludes native PyTorch/C++ RSS).
- **Config note:** Set `SEMANTIC_MODEL_CACHE_DIR=.model_cache` in `.env` when enabling semantic matching so the downloaded cache is reused offline without hitting the default `~/.cache/huggingface` path.
- **Not verified live:** General web search & unknown-company discovery via SearXNG (requires deploying SearXNG on a separate host or machine with more free RAM and setting `DISCOVERY_SEARXNG_BASE_URL`).
- **Residual SSRF risk:** `httpx` performs its own TCP DNS resolution after `resolve_and_validate_host()`, leaving a theoretical DNS-rebinding TOCTOU window; full immunity requires a custom pinned-IP `httpcore` socket backend or egress-filtering proxy in production.
