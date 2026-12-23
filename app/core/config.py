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

    @model_validator(mode="after")
    def _enforce_safe_debug_flag(self) -> "Settings":
        env = self.environment.strip().lower()
        if env in {"production", "prod", "staging"} and self.debug:
            raise ValueError(
                "DEBUG must be disabled in production and staging environments."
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
