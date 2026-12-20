"""Deterministic mock streaming TTS adapter emitting 24 kHz mono PCM."""

import asyncio
from collections.abc import AsyncIterator

import numpy as np


class MockTTSStreamProvider:
    """CPU-only mock TTS streamer conforming to ``TTSStreamProvider``."""

    def __init__(
        self,
        *,
        step_delay_ms: int = 10,
        sample_rate: int = 24000,
        chunk_duration_ms: int = 40,
        frequency_hz: float = 440.0,
    ) -> None:
        self._step_delay_ms = max(0, step_delay_ms)
        self._sample_rate = sample_rate
        self._chunk_samples = max(1, (sample_rate * chunk_duration_ms) // 1000)
        self._frequency_hz = frequency_hz

    def _build_pcm_chunk(self, chunk_index: int) -> bytes:
        """Generate a valid 16-bit signed little-endian mono PCM sine-wave chunk."""
        start_sample = chunk_index * self._chunk_samples
        indices = np.arange(start_sample, start_sample + self._chunk_samples, dtype=np.float64)
        waveform = 0.1 * np.sin(2.0 * np.pi * self._frequency_hz * indices / self._sample_rate)
        pcm_int16 = np.clip(waveform * 32767.0, -32768.0, 32767.0).astype("<i2")
        return pcm_int16.tobytes()

    async def synthesize_stream(
        self,
        text_sentence: str,
        *,
        voice: str = "af_bella",
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:
        """Yield 24 kHz, 16-bit mono PCM chunks and halt immediately on cancellation."""
        _ = voice
        cleaned = text_sentence.strip()
        if not cleaned:
            return

        chunk_count = max(2, min(25, len(cleaned.split())))
        delay_seconds = self._step_delay_ms / 1000.0

        for idx in range(chunk_count):
            if cancel_event.is_set():
                return

            yield self._build_pcm_chunk(idx)

            if delay_seconds > 0:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=delay_seconds)
                    return
                except TimeoutError:
                    pass
