"""Dependency injection container for the voice gateway service."""

from dataclasses import dataclass

from app.adapters.mock import (
    MockLLMStreamProvider,
    MockRetrieverProvider,
    MockSTTProvider,
    MockTTSStreamProvider,
)
from app.ports import (
    LLMStreamProvider,
    RetrieverProvider,
    STTProvider,
    TTSStreamProvider,
)
from shared.config import Settings


@dataclass(frozen=True, slots=True)
class ProviderRegistry:
    """Immutable bundle of the four core inference providers."""

    stt: STTProvider
    retriever: RetrieverProvider
    llm: LLMStreamProvider
    tts: TTSStreamProvider


def build_provider_registry(settings: Settings) -> ProviderRegistry:
    """Construct the provider registry according to ``settings.INFERENCE_MODE``."""
    if settings.INFERENCE_MODE == "mock":
        delay_ms = settings.MOCK_STEP_DELAY_MS
        return ProviderRegistry(
            stt=MockSTTProvider(step_delay_ms=delay_ms),
            retriever=MockRetrieverProvider(step_delay_ms=delay_ms),
            llm=MockLLMStreamProvider(step_delay_ms=delay_ms),
            tts=MockTTSStreamProvider(step_delay_ms=delay_ms),
        )

    if settings.INFERENCE_MODE == "live":
        raise NotImplementedError(
            "INFERENCE_MODE='live' is not wired yet. Live GPU adapters "
            "(faster-whisper, BGE-M3 + Qdrant, vLLM, Kokoro-82M) will be added in later tickets."
        )

    raise ValueError(f"Unsupported INFERENCE_MODE: {settings.INFERENCE_MODE!r}")
