from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    app_name: str = Field(default="Autonomous Job Hunter")
    app_version: str = Field(default="0.1.0")
    environment: str = Field(default="development")
    debug: bool = Field(default=False)
    api_prefix: str = Field(default="/api/v1")

    # CORS
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )

    # Database (Neon PostgreSQL)
    database_url: str | None = Field(default=None)
    db_echo: bool = Field(default=False)
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)
    db_pool_recycle: int = Field(default=300, ge=60)

    # Resume uploads
    upload_dir: str = Field(default="uploads")
    max_upload_size_bytes: int = Field(default=5 * 1024 * 1024, ge=1)

    # Authentication (JWT)
    jwt_secret_key: str | None = Field(default=None)
    jwt_algorithm: str = Field(default="HS256")
    jwt_access_token_expire_minutes: int = Field(default=30, ge=1, le=1440)

    # Rate limiting (single-worker in-memory; enforce at reverse proxy in production)
    rate_limit_enabled: bool = Field(default=True)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    rate_limit_register_per_window: int = Field(default=5, ge=1)
    rate_limit_login_per_window: int = Field(default=10, ge=1)
    rate_limit_resume_per_window: int = Field(default=20, ge=1)

    # Optional malware scanning via local ClamAV (`clamd` INSTREAM TCP)
    clamav_enabled: bool = Field(default=False)
    clamav_host: str = Field(default="127.0.0.1")
    clamav_port: int = Field(default=3310, ge=1, le=65535)
    clamav_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)

    # Optional local semantic matching (CPU-only Sentence Transformers; zero paid APIs)
    semantic_matching_enabled: bool = Field(default=False)
    semantic_model_name: str = Field(default="BAAI/bge-small-en-v1.5")
    semantic_model_cache_dir: str | None = Field(default=None)
    semantic_max_input_chars: int = Field(default=2000, ge=100, le=10000)
    semantic_batch_size: int = Field(default=16, ge=1, le=128)
    semantic_device: str = Field(default="cpu")
    semantic_strong_threshold: float = Field(default=0.74, ge=0.0, le=1.0)
    semantic_moderate_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    semantic_weak_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    semantic_hybrid_weight: float = Field(default=0.20, ge=0.0, le=0.5)

    # Autonomous resume-driven discovery (Phase 2.6)
    discovery_immediate_enabled: bool = Field(default=True)
    discovery_scheduler_enabled: bool = Field(default=False)
    discovery_schedule_interval_hours: int = Field(default=24, ge=1, le=168)
    discovery_max_queries_per_run: int = Field(default=6, ge=1, le=15)
    discovery_max_results_per_query: int = Field(default=20, ge=1, le=50)
    discovery_max_pages_per_run: int = Field(default=15, ge=1, le=50)
    discovery_max_concurrency: int = Field(default=3, ge=1, le=8)
    discovery_max_scheduled_candidates: int = Field(default=10, ge=1, le=100)
    discovery_greenhouse_boards: list[str] = Field(
        default_factory=lambda: ["gitlab", "stripe", "figma"]
    )
    discovery_lever_companies: list[str] = Field(
        default_factory=lambda: ["spotify", "palantir"]
    )
    discovery_searxng_base_url: str | None = Field(default=None)
    discovery_searxng_language: str = Field(default="en", max_length=16)
    discovery_searxng_categories: str = Field(default="general", max_length=64)
    discovery_searxng_timeout_seconds: float = Field(default=12.0, gt=0.0, le=60.0)
    discovery_task_stale_minutes: int = Field(default=15, ge=1, le=240)
    discovery_task_max_attempts: int = Field(default=3, ge=1, le=10)
    discovery_jobicy_enabled: bool = Field(default=True)

    @model_validator(mode="after")
    def _enforce_safe_production_config(self) -> "Settings":
        env = self.environment.strip().lower()
        if env in {"production", "prod", "staging"}:
            if self.debug:
                raise ValueError(
                    "DEBUG must be disabled in production and staging environments."
                )
            secret = (self.jwt_secret_key or "").strip()
            if len(secret) < 32 or secret.startswith("REPLACE_WITH_"):
                raise ValueError(
                    "JWT_SECRET_KEY must be set to a strong non-placeholder secret "
                    "(>= 32 chars) in production and staging environments."
                )
            if not self.cors_origins or any(
                o.strip() == "*" for o in self.cors_origins
            ):
                raise ValueError(
                    "CORS_ORIGINS must list explicit trusted origins (no wildcard '*') "
                    "in production and staging environments."
                )
            if not (self.database_url and self.database_url.strip()):
                raise ValueError(
                    "DATABASE_URL must be configured in production and staging environments."
                )
        return self

    @property
    def sqlalchemy_database_url(self) -> str | None:
        """Return a SQLAlchemy-compatible URL, normalizing standard Postgres schemes."""
        if not self.database_url:
            return None

        url = self.database_url.strip()
        if not url:
            return None

        if url.startswith("postgres://"):
            return "postgresql+psycopg://" + url[len("postgres://") :]
        if url.startswith("postgresql://"):
            return "postgresql+psycopg://" + url[len("postgresql://") :]
        return url


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
