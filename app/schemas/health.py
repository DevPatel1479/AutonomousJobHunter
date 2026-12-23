from typing import Literal

from pydantic import BaseModel


class RootResponse(BaseModel):
    """Response payload for the root `/` endpoint."""

    name: str
    version: str
    environment: str
    status: Literal["ok"]
    docs_url: str


class HealthResponse(BaseModel):
    """Response payload for the `/health` endpoint."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    database: Literal["connected", "disconnected", "not_configured"]
