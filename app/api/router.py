from fastapi import APIRouter

from app.api.routes.answers import router as answers_router
from app.api.routes.auth import router as auth_router
from app.api.routes.candidates import router as candidates_router
from app.api.routes.discovery import router as discovery_router
from app.api.routes.discovery_catalog import router as discovery_catalog_router
from app.api.routes.health import router as health_router
from app.api.routes.jobs import router as jobs_router
from app.api.routes.matches import router as matches_router
from app.api.routes.memories import router as memories_router
from app.api.routes.resumes import router as resumes_router

# Root-level endpoints (e.g., `/`, `/health`)
root_router = APIRouter()
root_router.include_router(health_router)
root_router.include_router(auth_router, prefix="/api/auth")
root_router.include_router(candidates_router, prefix="/api/candidates")
root_router.include_router(resumes_router, prefix="/api/resumes")
root_router.include_router(memories_router, prefix="/api/memories")
root_router.include_router(answers_router, prefix="/api/answers")
root_router.include_router(discovery_catalog_router, prefix="/api/jobs")
root_router.include_router(discovery_router, prefix="/api/jobs")
root_router.include_router(matches_router, prefix="/api/jobs")
root_router.include_router(jobs_router, prefix="/api/jobs")

# Versioned API endpoints (prefixed with `settings.api_prefix`, e.g., `/api/v1`)
api_router = APIRouter()
