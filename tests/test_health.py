from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.db.session import check_database_connection, dispose_engine, get_db
from app.main import app


@pytest.fixture(autouse=True)
def reset_state():
    """Ensure cached settings and DB engine state are isolated per test."""
    get_settings.cache_clear()
    dispose_engine()
    yield
    get_settings.cache_clear()
    dispose_engine()


def test_root_endpoint():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "Autonomous Job Hunter"
    assert payload["status"] == "ok"
    assert payload["docs_url"] == "/docs"
    assert "version" in payload
    assert "environment" in payload


def test_health_endpoint_without_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    # Bypass any local .env file during this test
    monkeypatch.setattr(
        "app.api.routes.health.get_settings",
        lambda: Settings(_env_file=None, database_url=None),
    )
    monkeypatch.setattr(
        "app.db.session.get_settings",
        lambda: Settings(_env_file=None, database_url=None),
    )

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "not_configured"


def test_health_endpoint_when_database_connected():
    with patch(
        "app.api.routes.health.check_database_connection",
        return_value="connected",
    ):
        with TestClient(app) as client:
            response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "connected"


def test_health_endpoint_when_database_disconnected():
    with patch(
        "app.api.routes.health.check_database_connection",
        return_value="disconnected",
    ):
        with TestClient(app) as client:
            response = client.get("/health")

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["database"] == "disconnected"


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        (
            "postgres://user:pass@example.neon.tech/db?sslmode=require",
            "postgresql+psycopg://user:pass@example.neon.tech/db?sslmode=require",
        ),
        (
            "postgresql://user:pass@example.neon.tech/db?sslmode=require",
            "postgresql+psycopg://user:pass@example.neon.tech/db?sslmode=require",
        ),
        (
            "postgresql+psycopg://user:pass@example.neon.tech/db?sslmode=require",
            "postgresql+psycopg://user:pass@example.neon.tech/db?sslmode=require",
        ),
        ("sqlite:///:memory:", "sqlite:///:memory:"),
        (None, None),
        ("   ", None),
    ],
)
def test_sqlalchemy_database_url_normalization(raw_url, expected):
    settings = Settings(_env_file=None, database_url=raw_url)
    assert settings.sqlalchemy_database_url == expected


def test_check_database_connection_with_in_memory_sqlite(monkeypatch):
    sqlite_settings = Settings(_env_file=None, database_url="sqlite:///:memory:")
    monkeypatch.setattr("app.db.session.get_settings", lambda: sqlite_settings)

    assert check_database_connection() == "connected"


def test_get_db_raises_when_database_url_missing(monkeypatch):
    empty_settings = Settings(_env_file=None, database_url=None)
    monkeypatch.setattr("app.db.session.get_settings", lambda: empty_settings)

    gen = get_db()
    with pytest.raises(RuntimeError, match="DATABASE_URL is not configured"):
        next(gen)
