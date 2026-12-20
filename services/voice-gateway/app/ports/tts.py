"""Streaming Text-to-Speech (TTS) provider port."""

import asyncio
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable


@runtime_checkable
class TTSStreamProvider(Protocol):
    """Contract for cancellable streaming TTS backends yielding 24 kHz mono PCM."""

    def synthesize_stream(
        self,
        text_sentence: str,
        *,
        voice: str = "af_bella",
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:
        """Yield 24 kHz, 16-bit mono PCM chunks, halting promptly when cancel_event is set."""
        ...
