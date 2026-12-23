from fastapi import APIRouter

from app.api.routes.health import router as health_router

# Root-level endpoints (e.g., `/`, `/health`)
root_router = APIRouter()
root_router.include_router(health_router)

# Versioned API endpoints (prefixed with `settings.api_prefix`, e.g., `/api/v1`)
api_router = APIRouter()
