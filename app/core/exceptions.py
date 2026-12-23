import logging

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import request_id_var

logger = logging.getLogger(__name__)


def _error_payload(detail: object, error_code: str) -> dict[str, object]:
    return {
        "detail": detail,
        "error_code": error_code,
        "request_id": request_id_var.get("-"),
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Install consistent, non-leaking exception handlers on the FastAPI app."""

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        _request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        error_code = (
            "unauthorized"
            if exc.status_code == status.HTTP_401_UNAUTHORIZED
            else "forbidden"
            if exc.status_code == status.HTTP_403_FORBIDDEN
            else "not_found"
            if exc.status_code == status.HTTP_404_NOT_FOUND
            else "conflict"
            if exc.status_code == status.HTTP_409_CONFLICT
            else "rate_limited"
            if exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
            else "http_error"
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.detail, error_code),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": err.get("msg", "Invalid input."),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload(sanitized_errors, "validation_error"),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        # Never leak stack traces, SQL, file paths, or secrets in HTTP responses.
        logger.error("Unhandled server exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                "An internal server error occurred.",
                "internal_error",
            ),
        )
