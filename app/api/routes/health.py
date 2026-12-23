from fastapi import APIRouter, Response, status

from app.core.config import get_settings
from app.db.session import check_database_connection
from app.schemas.health import HealthResponse, RootResponse

router = APIRouter(tags=["System"])


@router.get("/", response_model=RootResponse, summary="Service metadata")
def read_root() -> RootResponse:
    """Return basic metadata about the running API service."""
    settings = get_settings()
    return RootResponse(
        name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        status="ok",
        docs_url="/docs",
    )


@router.get("/health", response_model=HealthResponse, summary="Health check")
def health_check(response: Response) -> HealthResponse:
    """Report application health and database connectivity status."""
    settings = get_settings()
    db_status = check_database_connection()

    if db_status == "disconnected":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        service_status = "degraded"
    else:
        service_status = "ok"

    return HealthResponse(
        status=service_status,
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        database=db_status,
    )
