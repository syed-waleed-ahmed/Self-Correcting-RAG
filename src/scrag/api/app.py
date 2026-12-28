"""FastAPI application factory.

``create_app`` builds the app, wires a :class:`Container` (real or injected) via
the lifespan handler, registers the routes and installs the middleware and the
error handlers.
"""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from .. import __version__
from ..config import Settings, get_settings
from ..container import Container, build_container
from ..demo import RateLimiter
from ..logging_config import configure_logging, get_logger
from ..observability import configure_tracing, metrics, shutdown_tracing
from .error_handling import add_error_handlers
from .middleware import (
    REQUEST_ID_HEADER,
    BodyLimitMiddleware,
    FloodGuardMiddleware,
    MetricsMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from .routes import router
from .workspace import router as workspace_router

logger = get_logger(__name__)

# Multipart framing (boundaries, part headers) on top of the file itself.
_MULTIPART_OVERHEAD_BYTES = 16 * 1024


def create_app(
    settings: Settings | None = None,
    *,
    container: Container | None = None,
) -> FastAPI:
    """Create the FastAPI app.

    Args:
        settings: Configuration; falls back to the cached process settings.
        container: Pre-built dependency container. When provided (e.g. in tests),
            the lifespan handler reuses it instead of constructing the real,
            model-loading container.
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_output=settings.log_json)
    metrics.BUILD_INFO.labels(__version__).set(1)

    app = FastAPI(
        title="Self-Correcting RAG",
        version=__version__,
        summary="Multi-agent, self-correcting Retrieval-Augmented Generation API.",
        lifespan=_lifespan(settings, container),
    )
    _add_middleware(app, settings)
    add_error_handlers(app)

    # Versioned API, plus the original unversioned paths for existing clients
    # (hidden from the OpenAPI schema to avoid listing every route twice).
    app.include_router(router, prefix="/api/v1")
    app.include_router(router, include_in_schema=False)
    app.include_router(workspace_router, prefix="/api/v1")  # versioned only

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        """The bare API URL (linked from the README) opens the interactive docs."""
        return RedirectResponse("/docs", status_code=307)

    return app


def _lifespan(
    settings: Settings, container: Container | None
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        tracing = settings.otel_exporter != "none" and configure_tracing(
            settings.otel_exporter, service_name=settings.otel_service_name, version=__version__
        )
        c = app.state.container = container or build_container(settings)
        loaded = c.load_index()
        if c.persistence is not None:
            c.persistence.start()  # never blocks on the database (see Persistence.start)
        if settings.warm_up_on_start:
            # In the background, so the server answers health checks (and the UI's
            # wake-up poll) at once. A request that needs the model meanwhile waits
            # on the embedder's load lock instead of loading a second copy.
            threading.Thread(target=c.warm_up, name="scrag-warm-up", daemon=True).start()
        logger.info(
            "Startup complete (index loaded=%s, size=%d, llm=%s, persistence=%s)",
            loaded,
            len(c.store),
            settings.has_llm,
            c.persistence is not None,
        )
        try:
            yield
        finally:
            if c.persistence is not None:
                c.persistence.stop()
            if tracing:
                shutdown_tracing()

    return lifespan


def _add_middleware(app: FastAPI, settings: Settings) -> None:
    # Order matters: the last middleware added is the outermost. CORS wraps the
    # request-context layer so even sanitized 500s carry CORS headers, the flood
    # guard and body limit run inside it so their errors carry a request ID (the
    # guard first: it is the cheapest way to refuse a request), security headers
    # wrap the request context so sanitized 500s get them too, and metrics wrap
    # both so they see the final status.
    app.add_middleware(
        BodyLimitMiddleware,
        max_bytes=settings.max_request_bytes,
        upload_max_bytes=settings.upload_max_bytes + _MULTIPART_OVERHEAD_BYTES,
    )
    if settings.demo_mode:  # outside the body limit: a flood is refused before anything else
        app.add_middleware(
            FloodGuardMiddleware,
            limiter=RateLimiter(settings.demo_flood_limit_per_minute, settings.demo_flood_burst),
            forwarded_ip_header=settings.forwarded_ip_header,
            forwarded_ip_hops=settings.forwarded_ip_hops,
        )
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(MetricsMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[REQUEST_ID_HEADER, "Retry-After"],  # what web/lib/api.ts reads
    )
