import pytest

from app.core.rate_limit import rate_limiter


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """Isolate in-memory rate-limit state across tests."""
    rate_limiter.reset()
    yield
    rate_limiter.reset()
