"""Run 3-way evaluation (keyword vs semantic vs hybrid) across dev (44) & holdout (36) splits.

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
from app.services.semantic_matching.evaluation_compare import run_three_way_evaluation
from app.services.semantic_matching.evaluation_dataset import EVALUATION_DATASET
from app.services.semantic_matching.evaluation_holdout import HOLDOUT_EVALUATION_DATASET
from app.services.semantic_matching.model_manager import SemanticModelManager
from app.services.semantic_matching.semantic_config import (
    DEFAULT_MODEL_NAME,
    SemanticConfig,
)
from app.services.semantic_matching.similarity import cosine_similarity


def _print_report(label: str, rep) -> None:
    print(f"\n=== {label} (total={rep.total_pairs}, scored={rep.scored_pairs}, insufficient={rep.insufficient_pairs}) ===")
    print(
        f"SPEARMAN: keyword={rep.keyword_spearman} | semantic={rep.semantic_spearman} | hybrid={rep.hybrid_spearman}"
    )
    print(f"KEYWORD@{rep.keyword_metrics.threshold}:  {rep.keyword_metrics}")
    print(f"SEMANTIC@{rep.semantic_metrics.threshold}: {rep.semantic_metrics}")
    print(f"HYBRID@{rep.hybrid_metrics.threshold}:   {rep.hybrid_metrics}")
    print(f"CATEGORY_F1: {rep.category_f1}")
    print(f"SEM_FP ({len(rep.semantic_false_positives)}): {rep.semantic_false_positives}")
    print(f"SEM_FN ({len(rep.semantic_false_negatives)}): {rep.semantic_false_negatives}")
    print(f"HYB_FP ({len(rep.hybrid_false_positives)}): {rep.hybrid_false_positives}")
    print(f"HYB_FN ({len(rep.hybrid_false_negatives)}): {rep.hybrid_false_negatives}")
    print("THRESHOLD_SENSITIVITY (semantic):")
    for th, m in rep.threshold_sensitivity.items():
        print(f"  {th}: P={m.precision} R={m.recall} F1={m.f1} TP={m.tp} FP={m.fp} FN={m.fn} TN={m.tn}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 3-way semantic evaluation & CPU benchmark.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--cache-dir", default=None)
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
    cold_ms = (time.perf_counter() - t_cold) * 1000.0

    t_warm = time.perf_counter()
    sample = backend.encode(
        ["Built REST APIs with Django.", "Develop backend HTTP services."],
        normalize_embeddings=True,
    )
    warm_ms = (time.perf_counter() - t_warm) * 1000.0

    dev_rep = run_three_way_evaluation("dev", EVALUATION_DATASET, svc, config=cfg, backend=backend)
    holdout_rep = run_three_way_evaluation("holdout", HOLDOUT_EVALUATION_DATASET, svc, config=cfg, backend=backend)
    all_rep = run_three_way_evaluation(
        "combined", EVALUATION_DATASET + HOLDOUT_EVALUATION_DATASET, svc, config=cfg, backend=backend
    )

    svc.clear_cache()
    cand_50 = [f"Python engineer #{i} building FastAPI REST APIs and PostgreSQL schemas." for i in range(50)]
    job_50 = [f"Backend developer #{i} designing HTTP services and relational databases." for i in range(50)]
    t_50 = time.perf_counter()
    vecs_50 = svc.embed_texts(cand_50 + job_50, backend=backend)
    _ = [cosine_similarity(vecs_50[i], vecs_50[50 + i]) for i in range(50)]
    bench_50_ms = (time.perf_counter() - t_50) * 1000.0

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"MODEL: {cfg.model_name} | dim={len(sample[0])} | device=cpu")
    print(
        f"TIMING: cold_load={cold_ms:.1f} ms | warm_pair={warm_ms:.1f} ms | "
        f"bench_50_pairs={bench_50_ms:.1f} ms | python_tracemalloc_peak={peak_bytes / (1024 * 1024):.1f} MB"
    )
    _print_report("DEV SPLIT (44)", dev_rep)
    _print_report("HOLDOUT SPLIT (36)", holdout_rep)
    _print_report("COMBINED (80)", all_rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
