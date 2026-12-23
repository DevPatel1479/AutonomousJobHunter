from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Protocol

from app.services.semantic_matching.semantic_config import (
    DEFAULT_SEMANTIC_CONFIG,
    SemanticConfig,
)

logger = logging.getLogger(__name__)


class SemanticModelError(RuntimeError):
    """Base error for semantic model initialization or inference failures."""


class SemanticDependencyMissingError(SemanticModelError):
    """Raised when optional sentence-transformers dependencies are not installed."""


class SemanticModelNotInstalledError(SemanticModelError):
    """Raised when the configured model is not available in the local cache."""


class SemanticModelLoadError(SemanticModelError):
    """Raised when loading the configured local model fails."""


class EmbeddingBackend(Protocol):
    """Replaceable interface for local embedding providers."""

    model_name: str
    device: str

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        normalize_embeddings: bool = True,
    ) -> list[list[float]]: ...


class SentenceTransformerBackend:
    """Local CPU/device backend backed by `sentence-transformers`."""

    def __init__(
        self,
        *,
        model_name: str,
        cache_dir: str | None = None,
        device: str = "cpu",
        local_files_only: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise SemanticDependencyMissingError(
                "Optional package 'sentence-transformers' is not installed. "
                "Install it with: pip install -r requirements-semantic.txt"
            ) from exc

        safe_cache = _resolve_safe_cache_dir(cache_dir)
        kwargs: dict[str, object] = {
            "device": device,
            "local_files_only": local_files_only,
        }
        if safe_cache is not None:
            kwargs["cache_folder"] = str(safe_cache)

        try:
            self._model = SentenceTransformer(model_name, **kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if local_files_only and (
                "localentrynotfound" in msg
                or "not found" in msg
                or "cannot find" in msg
                or "offline" in msg
                or "couldn't connect" in msg
                or "local_files_only" in msg
            ):
                raise SemanticModelNotInstalledError(
                    f"Model '{model_name}' is not installed in the local cache. "
                    "Run: python scripts/download_semantic_model.py"
                ) from exc
            raise SemanticModelLoadError(
                f"Failed to load local semantic model '{model_name}': {type(exc).__name__}"
            ) from exc

        self.model_name = model_name
        self.device = device

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        normalize_embeddings: bool = True,
    ) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=False,
        )
        return [
            [float(v) for v in row]
            for row in (vectors.tolist() if hasattr(vectors, "tolist") else vectors)
        ]


def _resolve_safe_cache_dir(cache_dir: str | None) -> Path | None:
    if not cache_dir:
        return None
    if "\x00" in cache_dir:
        raise SemanticModelLoadError("Invalid model cache directory path.")
    return Path(cache_dir).expanduser().resolve()


class SemanticModelManager:
    """Thread-safe lazy singleton manager for local embedding models.

    Ordinary matching always uses `local_files_only=True` so no silent network
    downloads ever occur during API requests.
    """

    def __init__(self, config: SemanticConfig = DEFAULT_SEMANTIC_CONFIG) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._backend: EmbeddingBackend | None = None
        self._loaded_key: tuple[str, str | None, str] | None = None
        self.last_load_ms: float | None = None

    @property
    def config(self) -> SemanticConfig:
        return self._config

    @property
    def is_loaded(self) -> bool:
        return self._backend is not None

    def set_backend_for_testing(self, backend: EmbeddingBackend | None) -> None:
        """Inject a mock backend in automated tests without downloading models."""
        with self._lock:
            self._backend = backend
            self._loaded_key = (
                (self._config.model_name, self._config.cache_dir, self._config.device)
                if backend is not None
                else None
            )

    def get_backend(self, *, local_files_only: bool | None = None) -> EmbeddingBackend:
        """Lazily load and reuse the configured embedding backend."""
        use_local = (
            self._config.local_files_only
            if local_files_only is None
            else local_files_only
        )
        key = (self._config.model_name, self._config.cache_dir, self._config.device)

        with self._lock:
            if self._backend is not None and self._loaded_key == key:
                return self._backend

            t0 = time.perf_counter()
            backend = SentenceTransformerBackend(
                model_name=self._config.model_name,
                cache_dir=self._config.cache_dir,
                device=self._config.device,
                local_files_only=use_local,
            )
            self.last_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._backend = backend
            self._loaded_key = key
            logger.info(
                "semantic_model_loaded model=%s device=%s load_ms=%.2f local_only=%s",
                self._config.model_name,
                self._config.device,
                self.last_load_ms,
                use_local,
            )
            return backend

    def check_availability(self) -> tuple[str, str]:
        """Inspect status without triggering any model download."""
        if not self._config.enabled:
            return ("disabled", "Semantic matching is disabled via configuration.")
        if self._backend is not None:
            return ("available", f"Model '{self._config.model_name}' is loaded and ready.")
        try:
            self.get_backend(local_files_only=True)
            return ("available", f"Model '{self._config.model_name}' is installed and ready.")
        except SemanticDependencyMissingError as exc:
            return ("model_not_installed", str(exc))
        except SemanticModelNotInstalledError as exc:
            return ("model_not_installed", str(exc))
        except SemanticModelError as exc:
            return ("error", str(exc))

    def unload(self) -> None:
        with self._lock:
            self._backend = None
            self._loaded_key = None
