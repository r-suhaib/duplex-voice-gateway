"""API routers for health probes, batch audio REST, and WebSocket streaming."""

from app.api.audio import router as audio_router
from app.api.health import router as health_router
from app.api.ws import router as ws_router

__all__ = [
    "audio_router",
    "health_router",
    "ws_router",
]
