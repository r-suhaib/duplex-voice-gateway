"""Speech-to-Text (STT) provider port and result contract."""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class TranscriptResult(BaseModel):
    """Structured transcription result returned by an STT provider."""

    model_config = ConfigDict(frozen=True)

    text: str
    is_final: bool
    detected_language: str
    confidence: float = Field(ge=0.0, le=1.0)
    translated_text: str | None = None
    latency_ms: float = Field(ge=0.0)


@runtime_checkable
class STTProvider(Protocol):
    """Contract for streaming or utterance-level speech-to-text backends."""

    async def transcribe(
        self,
        audio_pcm: memoryview,
        *,
        language_hint: str | None = None,
        is_final: bool = True,
    ) -> TranscriptResult:
        """Transcribe a zero-copy 16 kHz, 16-bit mono PCM buffer."""
        ...
