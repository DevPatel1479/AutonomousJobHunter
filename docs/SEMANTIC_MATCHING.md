# Local Semantic Intelligence & Hybrid Job Matching (Phase 2.4)

This document records the research, architecture, offline setup, empirical evaluation, and limitations of the local semantic matching layer introduced in Phase 2.4.

No OpenAI API, paid LLM service, external AI API, GPU requirement, Redis, Celery, or pgvector is used.

## 1. Local Model Candidates Evaluated

Evaluated against our actual Windows laptop constraints (`Intel Core i5-8350U`, 4 cores / 8 threads, `7.62 GB` total RAM, `~0.93 GB` free RAM during development, `12.89 GB` free on `D:`):

| Model | Params / Disk Size | Vector Dim | Max Tokens | License | MTEB Eng Avg | Prefix Required? | Assessment |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| **`BAAI/bge-small-en-v1.5`** *(selected)* | ~33.4M (`128.28 MB` verified on disk) | **384** | **512** | **MIT** | **~62.17** | Optional (symmetric text works well) | Best quality-to-size ratio; double MiniLM's context window for resumes/JDs |
| `sentence-transformers/all-MiniLM-L6-v2` | ~22.7M (~90 MB) | 384 | 256 | Apache 2.0 | ~56.3 | None | Slightly smaller/faster, but lower retrieval quality and truncates at 256 tokens |
| `thenlper/gte-small` | ~33.4M (~67–130 MB) | 384 | 512 | MIT | ~61.36 | None | Strong runner-up, slightly lower MTEB average than BGE-small |
| `intfloat/e5-small-v2` | ~33.6M (~133 MB) | 384 | 512 | MIT | ~59.93 | **Required** (`query:` / `passage:`) | Lower MTEB average and stricter prompt-prefix requirement |

### Selection Rationale
`BAAI/bge-small-en-v1.5` was selected because it provides the highest MTEB English average among small CPU-friendly models, a **512-token context window** (essential for multi-sentence experience/project descriptions), compact **384-dim vectors**, a permissive **MIT license**, and a verified on-disk cache footprint of **`128.28 MB`**.

The model is isolated behind the replaceable `EmbeddingBackend` protocol in `app/services/semantic_matching/model_manager.py`, so switching models requires only changing `SEMANTIC_MODEL_NAME` and downloading the new model.

## 2. Installation & Offline Setup

Semantic dependencies are intentionally kept optional in `requirements-semantic.txt` so the core backend stays lightweight.

```powershell
# 1. Install CPU-only PyTorch wheel (avoids multi-GB CUDA packages)
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0,<3.0.0"

# 2. Install Sentence Transformers
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements-semantic.txt

# 3. Explicitly download the model ONCE into a local cache (gitignored)
.\.venv\Scripts\python.exe scripts/download_semantic_model.py --model BAAI/bge-small-en-v1.5 --cache-dir .model_cache
```

After step 3, ordinary matching runs **strictly offline** (`local_files_only=True`). API requests never trigger network calls or silent model downloads.

### Environment Configuration (`.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `SEMANTIC_MATCHING_ENABLED` | `false` | Explicitly opt in to local semantic matching |
| `SEMANTIC_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Hugging Face model identifier |
| `SEMANTIC_MODEL_CACHE_DIR` | `""` | Optional local cache directory (e.g. `.model_cache`) |
| `SEMANTIC_MAX_INPUT_CHARS` | `2000` | Bounded input length before embedding |
| `SEMANTIC_BATCH_SIZE` | `16` | CPU batch size |
| `SEMANTIC_DEVICE` | `cpu` | Inference device |
| `SEMANTIC_STRONG_THRESHOLD` | `0.74` | Calibrated from evaluation dataset (`strong` mean `0.7624`) |
| `SEMANTIC_MODERATE_THRESHOLD` | `0.65` | Calibrated binary cutoff (`F1 = 0.9130`) |
| `SEMANTIC_WEAK_THRESHOLD` | `0.55` | Separates weak (`0.5863`) from unrelated (`0.4709`) |
| `SEMANTIC_HYBRID_WEIGHT` | `0.20` | Conservative hybrid weight when semantic layer is enabled |

Check status without downloading via authenticated `GET /api/jobs/matches/semantic-status`.

## 3. Architecture

| Module | Responsibility |
| --- | --- |
| `app/services/semantic_matching/semantic_config.py` | Immutable `SemanticConfig` + calibrated thresholds & anisotropy floor/ceiling (`0.45`–`0.85`). |
| `app/services/semantic_matching/schemas.py` | `SemanticStatus`, `SemanticPairEvidence`, `SemanticMatchAssessment`, `SemanticStatusResponse`. |
| `app/services/semantic_matching/similarity.py` | Pure text sanitization/truncation, L2 normalization, cosine similarity, bounded excerpt helpers. |
| `app/services/semantic_matching/model_manager.py` | Thread-safe lazy singleton `SemanticModelManager` + `EmbeddingBackend` protocol + `SentenceTransformerBackend`. |
| `app/services/semantic_matching/embedding_service.py` | Batched inference with bounded in-process LRU cache (max 2,048 entries, SHA-256 keys). |
| `app/services/semantic_matching/evaluation_dataset.py` | 44 manually labeled candidate-job text pairs across `skills`, `experience`, `projects`, and `title`. |
| `app/services/semantic_matching/evaluation.py` | Spearman correlation, separation gap, binary Precision/Recall/F1, and false-positive diagnostics vs keyword Jaccard baseline. |
| `app/services/semantic_matching/hybrid.py` | Hybrid orchestration leaving `app/services/job_matching/engine.py` untouched and forbidding overrides of hard constraints. |

### Hybrid Decision Rules
- **Deterministic layer remains authoritative** for explicit hard constraints (`location_work_mode`, `employment_type`, `education`), candidate preferences, and `insufficient_data` guards.
- When any hard constraint reports `mismatch`, `semantic_weight_applied` is forced to `0.0` and `deterministic_alignment` is flagged `"conflicts"`.
- When semantic matching is disabled or the local model is not installed, `SemanticMatchAssessment.status` explicitly reports `"disabled"` or `"model_not_installed"` — **never** silently substituting keyword scores while claiming semantic matching succeeded.
- Raw `BAAI/bge-small-en-v1.5` cosine similarity is rescaled from `[0.45, 0.85] -> [0, 100]` before blending so cosine anisotropy (unrelated mean `0.4709`) does not inflate unrelated jobs.

## 4. Empirical Evaluation Results (Offline, Real Model)

Run via:
```powershell
.\.venv\Scripts\python.exe scripts/evaluate_semantic_matching.py --cache-dir .model_cache
```

### Dataset Summary
`44` manually labeled pairs across 4 categories (`skills`: 12, `experience`: 12, `projects`: 10, `title`: 10) and 5 human-defined labels (`strong`, `moderate`, `weak`, `unrelated`, `insufficient_evidence`). `40` pairs are scored; `4` `insufficient_evidence` pairs are inspected separately.

### Semantic (`BAAI/bge-small-en-v1.5`) vs Keyword Jaccard Baseline

| Metric | Semantic (`BGE-small-en-v1.5`) | Keyword Baseline (Jaccard) |
| --- | ---: | ---: |
| **Spearman rank correlation** | **`0.8451`** | `0.4098` |
| **Separation gap (`strong` − `unrelated`)** | **`0.2915`** | `0.0712` |
| Mean similarity — `strong` | **`0.7624`** | `0.0712` |
| Mean similarity — `moderate` | **`0.7119`** | `0.0596` |
| Mean similarity — `weak` | **`0.5863`** | `0.0371` |
| Mean similarity — `unrelated` | **`0.4709`** | `0.0000` |
| Binary TP / FP / FN / TN | **`21 / 2 / 2 / 15`** (`>= 0.65`) | `3 / 1 / 20 / 16` (`>= 0.15`) |
| Binary Precision | **`0.9130`** | `0.7500` |
| Binary Recall | **`0.9130`** | `0.1304` |
| Binary F1 | **`0.9130`** | `0.2222` |

### Notable Examples Rescued (18 total)
| Pair ID | Candidate ↔ Job (shortened) | Semantic | Keyword | Label |
| --- | --- | ---: | ---: | --- |
| `SK-01` | Django/REST/PostgreSQL ↔ backend services, HTTP interfaces, relational DBs | **`0.7125`** | `0.0000` | `strong` |
| `SK-02` | PostgreSQL schema/indexing ↔ SQL data modeling & RDBMS engineering | **`0.8400`** | `0.0000` | `strong` |
| `SK-03` | Flutter & Dart cross-platform ↔ unified iOS/Android single codebase | **`0.7430`** | `0.0000` | `strong` |
| `SK-05` | GitHub Actions & Docker ↔ CI/CD workflows & containerized deployment | **`0.8292`** | `0.0000` | `strong` |
| `EX-02` | Order/invoice REST endpoints ↔ e-commerce checkout/billing HTTP APIs | **`0.8053`** | `0.0000` | `strong` |
| `PR-01` | PDF resume ingestion & Postgres ↔ document processing & storage | **`0.7220`** | `0.0000` | `strong` |
| `SK-08` | Python CSV marketing scripts ↔ embedded Python/C++ IoT firmware | `0.5232` | `0.0526` | `weak` |
| `SK-09` | JavaScript HTML/CSS forms ↔ Java JVM microservices & Kafka | `0.5348` | `0.0000` | `weak` |
| `SK-10` | Backend Python/Django/Postgres ↔ Certified dental hygienist | `0.4790` | `0.0000` | `unrelated` |

### False Positives & Failure Modes Observed
1. **`EX-07` (`sem=0.6817`, expected `weak`)**: *"cloud billing budgets and vendor procurement"* vs *"cloud-native Kubernetes clusters and Terraform"*. Shared business/domain vocabulary fooled the bi-encoder.
2. **`TI-07` (`sem=0.6705`, expected `weak`)**: *"Frontend UI Engineer"* vs *"Site Reliability Engineer (SRE)"*. Shared role noun `"Engineer"` inflated similarity.
3. **`SK-12` (`sem=0.6778`, expected `insufficient_evidence`)**: *"Familiar with modern technologies and fast learner"* vs *"Strong engineering fundamentals required"*. Vague non-evidence scored above `0.65` — proving semantic similarity must never replace concrete skill/experience checks!
4. **Cosine anisotropy**: Even unrelated pairs average `0.4709` in `BGE-small-en-v1.5` space. Raw cosine values must never be displayed directly as "match percentages".

## 5. CPU Performance & Memory Benchmark

Measured on `Intel Core i5-8350U`, `7.62 GB RAM`, CPU-only, `.model_cache` (`128.28 MB`):

- **Cold model load** (includes importing `torch`/`transformers` + weight load under low free RAM): `80,710.3 ms` (~80.7 s)
- **Warm single pair**: `469.7 ms`
- **44-pair evaluation dataset (88 texts batched)**: `2,035.7 ms` (~2.0 s)
- **50 uncached candidate-job comparisons (100 unique texts batched)**: `2,059.1 ms` (~2.06 s, ~41 ms/pair)
- **Python `tracemalloc` peak**: `357.2 MB` (excludes native C++/PyTorch allocations, so total OS process RSS is higher)

## 6. Privacy & Security

- Resume and job data **never** leave the local machine; no third-party AI API is called.
- Ordinary matching enforces `local_files_only=True`.
- Cache keys use SHA-256 digests of normalized text, bounded to `2,048` entries.
- Logs record model name, device, and load duration — **never** resume contents or job descriptions.
- Explanation excerpts are capped at `160` characters.
- `GET /api/jobs/matches/semantic-status` requires JWT authentication.
- `.model_cache/` is excluded via `.gitignore`.
- No database migration was needed in Phase 2.4.

## 7. Known Limitations

- Bi-encoder embeddings reflect topical similarity rather than verified competency or years of experience.
- Cold load on a RAM-constrained CPU laptop is slow (~81 s), so the model must remain lazily loaded once per long-lived worker process rather than per request.
- Cross-domain false positives (`EX-07`, `TI-07`) and vague-text inflation (`SK-12`) remain possible; therefore `SEMANTIC_MATCHING_ENABLED` defaults to `false` (explicit opt-in) and semantic scores cannot override hard constraints.
- No `pgvector` index or persistent embedding storage exists yet; caching is in-process only.

## 9. Phase 2.5 End-to-End Integration & Expanded 80-Pair Evaluation

Phase 2.5 integrated `evaluate_hybrid_match` directly into the real matching workflow (`app/services/job_matching/service.py` + `persistence.py`) with:

- **Process-wide lazy singleton** (`app/services/semantic_matching/runtime.py`) so the model is loaded at most once per process and reused across `POST /api/jobs/matches/run`, `GET /api/jobs/{job_id}/match`, and `GET /api/jobs/matches/semantic-status`.
- **Single-pass batch pre-embedding** (`warm_batch_embeddings`) before the per-job scoring loop, eliminating redundant model invocations.
- **Project evidence** wired from active `ResumeVersion.structured_data.projects` and **approved** `projects` memories into `CandidateMatchInput.projects` (pending/rejected memories remain excluded).
- **Additive provenance migration** `d3ba2cb9da38` on `candidate_job_matches` storing `deterministic_score`, `semantic_score`, `scoring_method` (`deterministic` | `hybrid` | `deterministic_fallback`), `hybrid_version` (`hybrid_v1`), `semantic_enabled`, `semantic_status`, `semantic_model_name`, `semantic_model_version`, and `semantic_fallback_reason` (no raw embeddings persisted; historical rows backfilled with `deterministic_score = overall_score`).
- **Safe opt-in API control**: `use_semantic: bool | None` on `POST /api/jobs/matches/run` and `GET /api/jobs/{job_id}/match` (never accepts model names or filesystem paths from users). Default remains `SEMANTIC_MATCHING_ENABLED=false`.

### Semantic Similarity vs Skill Evidence vs Candidate Proficiency
- **Semantic similarity** measures conceptual/topical closeness between text snippets in `BGE-small-en-v1.5` embedding space.
- **Skill evidence** comes from structured resume extraction and approved `CandidateMemory` records.
- **Candidate proficiency** cannot be proven by an embedding score alone; human review and hard constraints remain authoritative.

### Expanded 80-Pair 3-Way Evaluation (`44 dev` + `36 unseen holdout`)
Dataset split cleanly with zero overlap between `evaluation_dataset.py` (44 dev) and `evaluation_holdout.py` (36 holdout). Measured offline on `BAAI/bge-small-en-v1.5` (`cpu`):

| Split | Metric | Keyword (`>=0.15`) | Semantic (`>=0.65`) | Hybrid (`>=20.0`) |
| --- | --- | ---: | ---: | ---: |
| **DEV (44 / 40 scored)** | Spearman | `0.4098` | **`0.8451`** | `0.7798` |
| **DEV (44 / 40 scored)** | F1 (TP/FP/FN/TN) | `0.2222` (3/1/20/16) | **`0.9130`** (21/2/2/15) | `0.8980` (22/4/1/13) |
| **HOLDOUT (36 / 32 scored)** | Spearman | `0.3025` | **`0.7489`** | `0.6304` |
| **HOLDOUT (36 / 32 scored)** | F1 (TP/FP/FN/TN) | `0.1053` (1/3/14/14) | `0.8387` (13/3/2/14) | **`0.9091`** (15/3/0/14) |
| **COMBINED (80 / 72 scored)** | Spearman | `0.3655` | **`0.8118`** | `0.7177` |
| **COMBINED (80 / 72 scored)** | F1 (TP/FP/FN/TN) | `0.1739` (4/4/34/30) | `0.8831` (34/5/4/29) | **`0.9024`** (37/7/1/27) |

**Combined Category F1:**
- `skills`: keyword `0.1538` | semantic **`1.0000`** | hybrid **`1.0000`**
- `experience`: keyword `0.0000` | semantic `0.8889` | hybrid **`0.9000`**
- `projects`: keyword `0.0000` | semantic `0.8000` | hybrid **`0.9412`**
- `title`: keyword `0.4000` | semantic **`0.8000`** | hybrid `0.7619`

**Threshold Sensitivity (Semantic, Combined 72 scored):**
- `0.55`: P=`0.7037`, R=`1.0000`, F1=`0.8261` (TP=38, FP=16, FN=0, TN=18)
- `0.60`: P=`0.8605`, R=`0.9737`, F1=`0.9136` (TP=37, FP=6, FN=1, TN=28)
- `0.65`: P=`0.8718`, R=`0.8947`, F1=`0.8831` (TP=34, FP=5, FN=4, TN=29)
- `0.70`: P=`0.9394`, R=`0.8158`, F1=`0.8732` (TP=31, FP=2, FN=7, TN=32)
- `0.75`: P=`0.9375`, R=`0.3947`, F1=`0.5556` (TP=15, FP=1, FN=23, TN=33)

**Key Holdout Finding:** All 3 semantic false positives on holdout (`HO-TI-04`, `HO-TI-06`, `HO-TI-07`) occurred on short job titles sharing `"Engineer"` or `"SaaS"`. Notice also **80 curated synthetic text pairs are not production accuracy proof** — real-world resume/JD distributions must be evaluated further once user feedback is collected.

**Phase 2.5 Timing (`Intel i5-8350U`, CPU-only):**
- Cold load: `69,373.0 ms` | Warm pair: `461.9 ms` | 50 uncached pairs: `1,732.6 ms` (~34.7 ms/pair) | Python `tracemalloc` peak: `357.3 MB` (native PyTorch/C++ RSS is higher).

## 8. Upgrading or Replacing the Model

1. Download the replacement model via `python scripts/download_semantic_model.py --model <hf-id> --cache-dir .model_cache`.
2. Re-run `python scripts/evaluate_semantic_matching.py --model <hf-id> --cache-dir .model_cache`.
3. Re-calibrate `SEMANTIC_STRONG_THRESHOLD`, `SEMANTIC_MODERATE_THRESHOLD`, `SEMANTIC_WEAK_THRESHOLD`, and `similarity_floor`/`similarity_ceiling` based on the new model's actual score distribution.
4. Update `SEMANTIC_MODEL_NAME` in `.env` — no matching business-logic rewrite is required.
