"""FastAPI entrypoint and application factory for the voice gateway service."""

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from app.api import audio_router, health_router, ws_router
from app.container import ProviderRegistry, build_provider_registry
from app.core.logging import (
    bind_trace_context,
    clear_trace_context,
    configure_logging,
    get_logger,
    new_trace_id,
)
from shared.config import Settings, get_settings

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    providers: ProviderRegistry | None = None,
) -> FastAPI:
    """Create and configure a FastAPI instance for the voice gateway."""
    resolved_settings = settings or get_settings()
    resolved_providers = (
        providers if providers is not None else build_provider_registry(resolved_settings)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(resolved_settings.LOG_LEVEL)
        app.state.settings = resolved_settings
        app.state.providers = resolved_providers
        logger.info(
            "gateway_started",
            app_env=resolved_settings.APP_ENV,
            inference_mode=resolved_settings.INFERENCE_MODE,
        )
        try:
            yield
        finally:
            logger.info("gateway_stopped", app_env=resolved_settings.APP_ENV)

    app = FastAPI(
        title="Duplex Voice Gateway",
        version="0.1.0",
        description=(
            "Real-time full-duplex UK Financial Regulation & Banking Support Voice AI Agent"
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.providers = resolved_providers

    @app.middleware("http")
    async def trace_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        trace_id = new_trace_id()
        request.state.trace_id = trace_id
        bind_trace_context(trace_id=trace_id)
        started_at = time.perf_counter()
        logger.info(
            "http_request_started",
            method=request.method,
            path=request.url.path,
        )
        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - started_at) * 1000.0
            response.headers["X-Trace-ID"] = trace_id
            logger.info(
                "http_request_completed",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=round(duration_ms, 2),
            )
            return response
        finally:
            clear_trace_context()

    app.include_router(health_router)
    app.include_router(audio_router)
    app.include_router(ws_router)
    return app


app = create_app()
