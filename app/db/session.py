import logging
from collections.abc import Generator
from typing import Literal

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

logger = logging.getLogger(__name__)

DatabaseStatus = Literal["connected", "disconnected", "not_configured"]

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _build_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy 2 Engine tuned for PostgreSQL (including Neon)."""
    settings = get_settings()
    engine_kwargs: dict[str, object] = {
        "echo": settings.db_echo,
        "pool_pre_ping": True,
    }

    if not database_url.startswith("sqlite"):
        engine_kwargs.update(
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_recycle=settings.db_pool_recycle,
        )

    return create_engine(database_url, **engine_kwargs)


def get_engine() -> Engine:
    """Lazily initialize and return the SQLAlchemy Engine."""
    global _engine
    if _engine is None:
        database_url = get_settings().sqlalchemy_database_url
        if not database_url:
            raise RuntimeError(
                "DATABASE_URL is not configured. Set it in your environment or .env file."
            )
        _engine = _build_engine(database_url)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Lazily initialize and return the SQLAlchemy sessionmaker."""
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(),
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )
    return _session_factory


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a database session per request."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()


def check_database_connection() -> DatabaseStatus:
    """Verify database connectivity without exposing credentials or URLs."""
    database_url = get_settings().sqlalchemy_database_url
    if not database_url:
        return "not_configured"

    try:
        engine = get_engine()
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return "connected"
    except SQLAlchemyError as exc:
        logger.warning("Database connectivity check failed: %s", type(exc).__name__)
        return "disconnected"


def dispose_engine() -> None:
    """Dispose the active SQLAlchemy engine pool and clear cached DB state."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
