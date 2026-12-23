"""Explicit one-time download script for the local semantic embedding model.

Usage:
    python scripts/download_semantic_model.py
    python scripts/download_semantic_model.py --model BAAI/bge-small-en-v1.5 --cache-dir .model_cache
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.semantic_matching.model_manager import SemanticModelManager
from app.services.semantic_matching.semantic_config import (
    DEFAULT_MODEL_NAME,
    SemanticConfig,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local embedding model for offline use.")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Hugging Face model ID")
    parser.add_argument("--cache-dir", default=None, help="Optional local cache directory")
    parser.add_argument("--device", default="cpu", help="Inference device (default: cpu)")
    args = parser.parse_args()

    cfg = SemanticConfig(
        enabled=True,
        model_name=args.model,
        cache_dir=args.cache_dir,
        device=args.device,
        local_files_only=False,
    )
    manager = SemanticModelManager(config=cfg)
    print(f"Downloading/initializing model '{cfg.model_name}' on device='{cfg.device}'...")
    t0 = time.perf_counter()
    backend = manager.get_backend(local_files_only=False)
    sample = backend.encode(["Test embedding initialization."], normalize_embeddings=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"Ready! dim={len(sample[0])} | elapsed={elapsed_ms:.1f} ms | "
        f"cache_dir={cfg.cache_dir or 'default HuggingFace cache'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
