"""Streaming Large Language Model (LLM) provider port."""

import asyncio
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from .retriever import RetrievedChunk


@runtime_checkable
class LLMStreamProvider(Protocol):
    """Contract for cancellable token-streaming LLM inference backends."""

    def stream_reply(
        self,
        user_text: str,
        context_chunks: list[RetrievedChunk],
        conversation_history: list[dict[str, str]],
        *,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[str]:
        """Yield incremental text tokens, halting promptly when cancel_event is set."""
        ...
