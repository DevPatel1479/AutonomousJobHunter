from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.core.rate_limit import resume_processing_rate_limit
from app.db.session import get_db
from app.models import DiscoveryRun, Job, User
from app.models.enums import JobStatus, WorkMode
from app.schemas.job import DiscoveryRunResponse, JobResponse
from app.services.job_discovery.adapter import DiscoveryQuery
from app.services.job_discovery.ingestion import ingest_jobs_from_adapter
from app.services.job_discovery.sources.jobicy import JobicySourceAdapter

router = APIRouter(tags=["Jobs & Discovery"])


class JobDiscoveryTriggerRequest(BaseModel):
    """Controlled parameters for triggering a Jobicy discovery run."""

    keywords: str | None = Field(default="python", max_length=100)
    location: str | None = Field(default=None, max_length=100)
    page_size: int = Field(default=25, ge=1, le=50)
    max_pages: int = Field(default=1, ge=1, le=3)


def _require_discovery_trigger_allowed(settings: Settings) -> None:
    """Fail closed outside local dev/test until admin RBAC roles exist."""
    env = settings.environment.strip().lower()
    if env not in {"development", "local", "test"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Manual discovery triggers are disabled in this environment until admin roles are configured.",
        )


@router.post(
    "/discovery/run",
    response_model=DiscoveryRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Trigger a bounded Jobicy discovery run (local/dev MVP only)",
    dependencies=[Depends(resume_processing_rate_limit)],
)
async def trigger_job_discovery(
    payload: JobDiscoveryTriggerRequest,
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DiscoveryRunResponse:
    """Run a bounded ingestion pass against the permitted Jobicy public API."""
    _require_discovery_trigger_allowed(settings)
    adapter = JobicySourceAdapter()
    query = DiscoveryQuery(
        keywords=payload.keywords,
        location=payload.location,
        page_size=payload.page_size,
    )
    run = await ingest_jobs_from_adapter(
        db=db,
        adapter=adapter,
        query=query,
        max_pages=payload.max_pages,
    )
    return DiscoveryRunResponse.model_validate(run)


@router.get(
    "",
    response_model=list[JobResponse],
    status_code=status.HTTP_200_OK,
    summary="List discovered jobs with bounded pagination",
)
def list_jobs(
    source_name: str | None = Query(default=None, max_length=100),
    work_mode: WorkMode | None = Query(default=None),
    job_status: JobStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[JobResponse]:
    """Return normalized discovered jobs with stable ordering and pagination."""
    stmt = select(Job)
    if source_name is not None:
        stmt = stmt.where(Job.source_name == source_name.strip().lower())
    if work_mode is not None:
        stmt = stmt.where(Job.work_mode == work_mode)
    if job_status is not None:
        stmt = stmt.where(Job.status == job_status)

    stmt = (
        stmt.order_by(Job.last_seen_at.desc(), Job.id.asc())
        .limit(limit)
        .offset(offset)
    )
    rows = db.scalars(stmt).all()
    return [JobResponse.model_validate(row) for row in rows]


@router.get(
    "/discovery/runs",
    response_model=list[DiscoveryRunResponse],
    status_code=status.HTTP_200_OK,
    summary="List discovery run audit records",
)
def list_discovery_runs(
    source_name: str | None = Query(default=None, max_length=100),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DiscoveryRunResponse]:
    """Return discovery run execution records ordered newest-first."""
    stmt = select(DiscoveryRun)
    if source_name is not None:
        stmt = stmt.where(DiscoveryRun.source_name == source_name.strip().lower())
    stmt = (
        stmt.order_by(DiscoveryRun.started_at.desc(), DiscoveryRun.id.asc())
        .limit(limit)
        .offset(offset)
    )
    rows = db.scalars(stmt).all()
    return [DiscoveryRunResponse.model_validate(row) for row in rows]
