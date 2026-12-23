"""Evaluate the local semantic model against the keyword baseline and benchmark CPU speed.

Usage:
    python scripts/evaluate_semantic_matching.py --cache-dir .model_cache
"""
from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.semantic_matching.embedding_service import EmbeddingService
from app.services.semantic_matching.evaluation import evaluate_dataset
from app.services.semantic_matching.evaluation_dataset import EVALUATION_DATASET
from app.services.semantic_matching.model_manager import SemanticModelManager
from app.services.semantic_matching.semantic_config import (
    DEFAULT_MODEL_NAME,
    SemanticConfig,
)
from app.services.semantic_matching.similarity import cosine_similarity


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real local semantic evaluation & CPU benchmark.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--semantic-threshold", type=float, default=0.65)
    parser.add_argument("--keyword-threshold", type=float, default=0.15)
    args = parser.parse_args()

    cfg = SemanticConfig(
        enabled=True,
        model_name=args.model,
        cache_dir=args.cache_dir,
        device="cpu",
        local_files_only=True,
    )
    manager = SemanticModelManager(config=cfg)
    svc = EmbeddingService(manager=manager, config=cfg)

    tracemalloc.start()
    t_cold = time.perf_counter()
    backend = manager.get_backend(local_files_only=True)
    cold_load_ms = (time.perf_counter() - t_cold) * 1000.0

    # Warm single-pair timing
    t_warm0 = time.perf_counter()
    sample_vecs = backend.encode(
        [
            "Built REST APIs using Django and PostgreSQL.",
            "Experience developing backend services, HTTP interfaces, and relational database systems.",
        ],
        normalize_embeddings=True,
    )
    warm_pair_ms = (time.perf_counter() - t_warm0) * 1000.0
    dim = len(sample_vecs[0])

    # Run full 44-pair evaluation dataset
    t_eval = time.perf_counter()
    report = evaluate_dataset(
        svc,
        dataset=EVALUATION_DATASET,
        semantic_threshold=args.semantic_threshold,
        keyword_threshold=args.keyword_threshold,
        backend=backend,
    )
    eval_ms = (time.perf_counter() - t_eval) * 1000.0

    # Benchmark 50 uncached candidate-job comparisons (100 unique texts)
    svc.clear_cache()
    cand_50 = [f"Software engineer #{i} skilled in Python, FastAPI, PostgreSQL, REST APIs, and Docker." for i in range(50)]
    job_50 = [f"Seeking backend developer #{i} to design HTTP services and relational databases." for i in range(50)]
    t_50 = time.perf_counter()
    vecs_50 = svc.embed_texts(cand_50 + job_50, backend=backend)
    _ = [cosine_similarity(vecs_50[i], vecs_50[50 + i]) for i in range(50)]
    bench_50_ms = (time.perf_counter() - t_50) * 1000.0

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"MODEL: {report.model_name} | dim={dim} | device=cpu")
    print(
        f"TIMING: cold_load={cold_load_ms:.1f} ms | warm_pair={warm_pair_ms:.1f} ms | "
        f"eval_44_pairs={eval_ms:.1f} ms | bench_50_pairs={bench_50_ms:.1f} ms | "
        f"python_tracemalloc_peak={peak_bytes / (1024 * 1024):.1f} MB"
    )
    print(f"PAIRS: total={report.total_pairs} scored={report.scored_pairs} insufficient={report.insufficient_pairs}")
    print(f"SPEARMAN: semantic={report.semantic_spearman} vs keyword={report.keyword_spearman}")
    print(f"SEP_GAP (strong-unrelated): semantic={report.semantic_separation_gap} vs keyword={report.keyword_separation_gap}")
    print(f"SEMANTIC_MEANS: {report.semantic_mean_by_label}")
    print(f"KEYWORD_MEANS:  {report.keyword_mean_by_label}")
    print(f"SEMANTIC_BIN@{report.semantic_binary.threshold}: {report.semantic_binary}")
    print(f"KEYWORD_BIN@{report.keyword_binary.threshold}:  {report.keyword_binary}")
    print(f"IMPROVED_OVER_KEYWORD ({len(report.improved_over_keyword)}): {report.improved_over_keyword}")
    print(f"SEMANTIC_FALSE_POSITIVES ({len(report.semantic_false_positives)}): {report.semantic_false_positives}")
    print("\n--- SAMPLE ROWS ---")
    for r in report.rows:
        print(f"{r.pair_id:5s} | {r.category:10s} | {r.expected_label:21s} | sem={str(r.semantic_score):8s} | kw={str(r.keyword_score):8s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
