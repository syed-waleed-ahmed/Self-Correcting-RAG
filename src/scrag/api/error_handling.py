"""The error contract of the API.

Every non-validation error response has the body
``{"error": <code>, "detail": <client-safe message>, "request_id": <id>}`` and an
``X-Request-ID`` header. Internal details (paths, provider responses, stack traces)
are logged under that request ID and never returned to the client. Request
validation errors keep FastAPI's standard 422 shape.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..errors import ScragError
from ..logging_config import get_logger, request_id_var

logger = get_logger(__name__)

_HTTP_ERROR_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    411: "length_required",
    413: "payload_too_large",
    422: "validation_error",
    429: "rate_limited",
    503: "service_unavailable",
}


def error_body(code: str, detail: object) -> dict[str, Any]:
    return {"error": code, "detail": detail, "request_id": request_id_var.get()}


def internal_error_body() -> dict[str, Any]:
    """The answer to an unexpected exception, which is only described in the log."""
    return error_body("internal_error", "An internal error occurred.")


def log_failure(exc: ScragError, where: str) -> None:
    """Log a failure of the server as an error, and a refused request as information."""
    level = logging.ERROR if exc.http_status >= 500 else logging.INFO
    logger.log(level, "%s %s: %s", exc.code, where, exc)


def add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ScragError)
    async def _scrag_error_handler(request: Request, exc: ScragError) -> JSONResponse:
        log_failure(exc, f"on {request.url.path}")
        return JSONResponse(
            status_code=exc.http_status,
            content=error_body(exc.code, exc.public_message),
            headers=exc.headers or None,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        try:
            return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})
        except (ValueError, RecursionError):
            # They quote the input: NaN, a lone surrogate or very deep nesting can't be sent back.
            plain = [{key: error[key] for key in ("type", "loc", "msg")} for error in errors]
            return JSONResponse(status_code=422, content={"detail": plain})

    @app.exception_handler(StarletteHTTPException)
    async def _http_error_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _HTTP_ERROR_CODES.get(exc.status_code, "http_error")
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(code, exc.detail),
            headers=getattr(exc, "headers", None),
        )
