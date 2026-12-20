"""Hybrid retriever (RAG) provider port and chunk contract."""

from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict


class RetrievedChunk(BaseModel):
    """Regulatory source chunk returned by a retriever backend."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    text: str
    score: float
    source_type: Literal["fca_handbook", "fos_decision"]
    citation_code: str
    title: str
    effective_date: str | None = None
    source_url: str


@runtime_checkable
class RetrieverProvider(Protocol):
    """Contract for hybrid vector/keyword regulatory document retrieval."""

    async def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        filters: dict[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        """Search indexed UK banking regulation sources for relevant chunks."""
        ...
