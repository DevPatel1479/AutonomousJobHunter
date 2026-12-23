from __future__ import annotations

import threading

from app.core.config import Settings, get_settings
from app.services.semantic_matching.embedding_service import EmbeddingService
from app.services.semantic_matching.model_manager import SemanticModelManager
from app.services.semantic_matching.semantic_config import SemanticConfig

_LOCK = threading.Lock()
_INSTANCES: dict[tuple[str, str | None, str], tuple[SemanticModelManager, EmbeddingService]] = {}


def _key(config: SemanticConfig) -> tuple[str, str | None, str]:
    return (config.model_name, config.cache_dir, config.device)


def get_semantic_runtime(
    config: SemanticConfig | None = None,
    *,
    settings: Settings | None = None,
) -> tuple[SemanticModelManager, EmbeddingService]:
    """Return a shared process-wide (model_manager, embedding_service) singleton.

    Ensures the local embedding model is loaded at most once per process and
    reused safely across concurrent matching and status requests.
    """
    cfg = config or SemanticConfig.from_settings(settings or get_settings())
    instance_key = _key(cfg)

    with _LOCK:
        existing = _INSTANCES.get(instance_key)
        if existing is not None:
            manager, service = existing
            return manager, service

        manager = SemanticModelManager(config=cfg)
        service = EmbeddingService(manager=manager, config=cfg)
        _INSTANCES[instance_key] = (manager, service)
        return manager, service


def reset_semantic_runtime_for_testing() -> None:
    """Clear cached singleton instances between tests."""
    with _LOCK:
        for manager, service in _INSTANCES.values():
            service.clear_cache()
            manager.unload()
        _INSTANCES.clear()
