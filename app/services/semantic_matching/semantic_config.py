from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings, get_settings

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_MODEL_VERSION = "v1.5"


@dataclass(frozen=True)
class SemanticConfig:
    """Immutable configuration controlling local CPU semantic matching."""

    enabled: bool = False
    model_name: str = DEFAULT_MODEL_NAME
    model_version: str = DEFAULT_MODEL_VERSION
    cache_dir: str | None = None
    max_input_chars: int = 2000
    batch_size: int = 16
    device: str = "cpu"
    local_files_only: bool = True
    max_cache_entries: int = 2048
    strong_threshold: float = 0.74
    moderate_threshold: float = 0.65
    weak_threshold: float = 0.55
    similarity_floor: float = 0.45
    similarity_ceiling: float = 0.85
    hybrid_semantic_weight: float = 0.20

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "SemanticConfig":
        cfg = settings or get_settings()
        return cls(
            enabled=cfg.semantic_matching_enabled,
            model_name=cfg.semantic_model_name,
            cache_dir=cfg.semantic_model_cache_dir,
            max_input_chars=cfg.semantic_max_input_chars,
            batch_size=cfg.semantic_batch_size,
            device=cfg.semantic_device,
            local_files_only=True,
            strong_threshold=cfg.semantic_strong_threshold,
            moderate_threshold=cfg.semantic_moderate_threshold,
            weak_threshold=cfg.semantic_weak_threshold,
            hybrid_semantic_weight=cfg.semantic_hybrid_weight,
        )


DEFAULT_SEMANTIC_CONFIG = SemanticConfig()
