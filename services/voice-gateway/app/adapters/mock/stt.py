"""Deterministic mock Speech-to-Text (STT) adapter."""

import asyncio
import time

from app.ports.stt import TranscriptResult

_DEFAULT_MOCK_TRANSCRIPT = (
    "How long does a UK bank have to respond to my complaint under FCA DISP 1.4 rules?"
)


class MockSTTProvider:
    """CPU-only mock STT adapter conforming to ``STTProvider``."""

    def __init__(
        self,
        *,
        step_delay_ms: int = 10,
        default_text: str = _DEFAULT_MOCK_TRANSCRIPT,
    ) -> None:
        self._step_delay_ms = max(0, step_delay_ms)
        self._default_text = default_text

    async def transcribe(
        self,
        audio_pcm: memoryview,
        *,
        language_hint: str | None = None,
        is_final: bool = True,
    ) -> TranscriptResult:
        """Return a deterministic transcript without copying ``audio_pcm``."""
        started_at = time.perf_counter()

        if self._step_delay_ms > 0:
            await asyncio.sleep(self._step_delay_ms / 1000.0)

        detected_language = language_hint or "en"
        text = self._default_text if audio_pcm.nbytes > 0 else ""
        translated_text = text if text and detected_language != "en" else None
        latency_ms = (time.perf_counter() - started_at) * 1000.0

        return TranscriptResult(
            text=text,
            is_final=is_final,
            detected_language=detected_language,
            confidence=0.96 if is_final else 0.78,
            translated_text=translated_text,
            latency_ms=latency_ms,
        )
