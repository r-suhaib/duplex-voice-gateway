"""Deterministic mock streaming LLM adapter with cooperative cancellation."""

import asyncio
from collections.abc import AsyncIterator

from app.ports.retriever import RetrievedChunk


class MockLLMStreamProvider:
    """CPU-only mock LLM streamer conforming to ``LLMStreamProvider``."""

    def __init__(self, *, step_delay_ms: int = 10) -> None:
        self._step_delay_ms = max(0, step_delay_ms)

    async def stream_reply(
        self,
        user_text: str,
        context_chunks: list[RetrievedChunk],
        conversation_history: list[dict[str, str]],
        *,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[str]:
        """Yield incremental tokens and halt immediately when ``cancel_event`` is set."""
        _ = (user_text, conversation_history)

        if context_chunks:
            citations = ", ".join(chunk.citation_code for chunk in context_chunks[:2])
            reply = (
                f"Based on UK regulatory guidance ({citations}), your bank must investigate "
                "your complaint fairly and issue a final response within eight weeks. "
                "If you remain unhappy, you can refer the case to the Financial Ombudsman Service."
            )
        else:
            reply = (
                "Under FCA DISP 1.4 complaint handling rules, a firm must assess your complaint "
                "impartially and normally send a final response within eight weeks."
            )

        words = reply.split(" ")
        delay_seconds = self._step_delay_ms / 1000.0

        for idx, word in enumerate(words):
            if cancel_event.is_set():
                return

            token = word if idx == len(words) - 1 else f"{word} "
            yield token

            if delay_seconds > 0:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=delay_seconds)
                    return
                except TimeoutError:
                    pass
