"""Liveness and readiness health probe routes."""

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from app.container import ProviderRegistry
from app.ports import (
    LLMStreamProvider,
    RetrieverProvider,
    STTProvider,
    TTSStreamProvider,
)
from shared.config import Settings

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def health_live() -> dict[str, str]:
    """Liveness probe confirming the gateway process is responsive."""
    return {"status": "alive"}


@router.get("/ready")
async def health_ready(request: Request) -> JSONResponse:
    """Readiness probe verifying inference provider wiring and runtime mode."""
    settings: Settings | None = getattr(request.app.state, "settings", None)
    providers: ProviderRegistry | None = getattr(request.app.state, "providers", None)

    inference_mode = settings.INFERENCE_MODE if settings is not None else "unknown"

    provider_status = {
        "stt": "ok"
        if providers is not None and isinstance(providers.stt, STTProvider)
        else "unavailable",
        "retriever": (
            "ok"
            if providers is not None and isinstance(providers.retriever, RetrieverProvider)
            else "unavailable"
        ),
        "llm": (
            "ok"
            if providers is not None and isinstance(providers.llm, LLMStreamProvider)
            else "unavailable"
        ),
        "tts": (
            "ok"
            if providers is not None and isinstance(providers.tts, TTSStreamProvider)
            else "unavailable"
        ),
    }

    is_ready = settings is not None and all(state == "ok" for state in provider_status.values())
    payload = {
        "status": "ready" if is_ready else "degraded",
        "inference_mode": inference_mode,
        "providers": provider_status,
    }
    status_code = status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=status_code, content=payload)
