import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router, root_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_structured_logging, request_id_var
from app.db.session import dispose_engine

logger = logging.getLogger(__name__)
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle."""
    yield
    dispose_engine()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    configure_structured_logging("DEBUG" if settings.debug else "INFO")

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
    )

    register_exception_handlers(application)

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        req_id = (
            incoming_id
            if _SAFE_REQUEST_ID_RE.match(incoming_id)
            else uuid.uuid4().hex
        )
        token = request_id_var.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 1)
            request_id_var.reset(token)

        response.headers["X-Request-ID"] = req_id
        # Re-bind briefly so the access log carries the exact request_id.
        log_token = request_id_var.set(req_id)
        try:
            logger.info(
                "http_request method=%s path=%s status=%d duration_ms=%.1f",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
            )
        finally:
            request_id_var.reset(log_token)
        return response

    allow_wildcard_origin = "*" in settings.cors_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=not allow_wildcard_origin,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(root_router)
    application.include_router(api_router, prefix=settings.api_prefix)

    return application


app = create_app()
