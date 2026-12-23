from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

from app.services.semantic_matching.model_manager import (
    EmbeddingBackend,
    SemanticModelManager,
)
from app.services.semantic_matching.semantic_config import (
    DEFAULT_SEMANTIC_CONFIG,
    SemanticConfig,
)
from app.services.semantic_matching.similarity import (
    cosine_similarity,
    normalize_vector,
    prepare_text,
)


class EmbeddingService:
    """Batched, cached, privacy-safe embedding service backed by a replaceable manager."""

    def __init__(
        self,
        manager: SemanticModelManager | None = None,
        config: SemanticConfig = DEFAULT_SEMANTIC_CONFIG,
    ) -> None:
        self._config = config
        self._manager = manager or SemanticModelManager(config=config)
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def config(self) -> SemanticConfig:
        return self._config

    @property
    def manager(self) -> SemanticModelManager:
        return self._manager

    def _cache_key(self, normalized_text: str) -> str:
        digest = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
        return f"{self._config.model_name}:{digest}"

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()
            self.cache_hits = 0
            self.cache_misses = 0

    def embed_texts(
        self,
        texts: list[object],
        *,
        backend: EmbeddingBackend | None = None,
    ) -> list[list[float]]:
        """Embed texts in batches, returning normalized vectors aligned to input order.

        Empty/malformed entries yield `[]` and are never passed to the model.
        Identical sanitized texts hit the bounded in-process LRU cache.
        """
        results: list[list[float]] = [[] for _ in texts]
        to_encode_keys: list[str] = []
        to_encode_texts: list[str] = []
        pending_indices: dict[str, list[int]] = {}

        for idx, raw in enumerate(texts):
            cleaned = prepare_text(raw, max_chars=self._config.max_input_chars)
            if not cleaned:
                continue
            key = self._cache_key(cleaned)
            with self._cache_lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self.cache_hits += 1
                    results[idx] = cached
                    continue
            if key in pending_indices:
                with self._cache_lock:
                    self.cache_hits += 1
                pending_indices[key].append(idx)
            else:
                with self._cache_lock:
                    self.cache_misses += 1
                pending_indices[key] = [idx]
                to_encode_keys.append(key)
                to_encode_texts.append(cleaned)

        if not to_encode_texts:
            return results

        active_backend = backend or self._manager.get_backend()
        raw_vectors = active_backend.encode(
            to_encode_texts,
            batch_size=self._config.batch_size,
            normalize_embeddings=True,
        )
        if len(raw_vectors) != len(to_encode_texts):
            raise RuntimeError("Embedding backend returned mismatched vector count.")

        with self._cache_lock:
            for key, raw_vec in zip(to_encode_keys, raw_vectors, strict=True):
                norm_vec = normalize_vector(raw_vec)
                if norm_vec:
                    self._cache[key] = norm_vec
                    self._cache.move_to_end(key)
                    while len(self._cache) > self._config.max_cache_entries:
                        self._cache.popitem(last=False)
                for idx in pending_indices[key]:
                    results[idx] = norm_vec

        return results

    def similarity(
        self,
        text_a: object,
        text_b: object,
        *,
        backend: EmbeddingBackend | None = None,
    ) -> float | None:
        """Compute normalized cosine similarity between two texts."""
        vec_a, vec_b = self.embed_texts([text_a, text_b], backend=backend)
        if not vec_a or not vec_b:
            return None
        return cosine_similarity(vec_a, vec_b)
