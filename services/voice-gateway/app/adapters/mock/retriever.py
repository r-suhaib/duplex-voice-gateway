"""Deterministic mock hybrid retriever (RAG) adapter."""

import asyncio

from app.ports.retriever import RetrievedChunk

_MOCK_CORPUS: tuple[RetrievedChunk, ...] = (
    RetrievedChunk(
        chunk_id="fca-disp-1-4-1r-001",
        text=(
            "Under FCA DISP 1.4.1R, a respondent must investigate a complaint competently, "
            "diligently, and impartially, and under DISP 1.6.2R must issue a final response "
            "within eight weeks of receiving the complaint."
        ),
        score=0.94,
        source_type="fca_handbook",
        citation_code="DISP 1.4.1R",
        title="Complaint resolution rules",
        effective_date="2024-01-01",
        source_url="https://www.handbook.fca.org.uk/handbook/DISP/1/4.html",
    ),
    RetrievedChunk(
        chunk_id="fca-conc-5b-2-1r-001",
        text=(
            "Under FCA CONC 5B.2.1R, a firm must undertake a reasonable assessment of "
            "creditworthiness before entering into a regulated credit agreement, considering "
            "whether the customer can make repayments without undue difficulty."
        ),
        score=0.89,
        source_type="fca_handbook",
        citation_code="CONC 5B.2.1R",
        title="Assessing creditworthiness and affordability",
        effective_date="2023-07-31",
        source_url="https://www.handbook.fca.org.uk/handbook/CONC/5B/2.html",
    ),
    RetrievedChunk(
        chunk_id="fca-conc-7-3-4r-001",
        text=(
            "Under FCA CONC 7.3.4R, a firm must treat customers in default or in arrears "
            "difficulties with forbearance and due consideration, giving them reasonable "
            "time to repay a debt."
        ),
        score=0.86,
        source_type="fca_handbook",
        citation_code="CONC 7.3.4R",
        title="Treatment of customers in default or arrears",
        effective_date="2023-07-31",
        source_url="https://www.handbook.fca.org.uk/handbook/CONC/7/3.html",
    ),
    RetrievedChunk(
        chunk_id="fos-drn-4829104-001",
        text=(
            "In Financial Ombudsman Service decision DRN-4829104, the bank failed to issue "
            "a final response within eight weeks and did not inform the complainant of their "
            "right to refer the matter to the FOS. The complaint was upheld with redress."
        ),
        score=0.83,
        source_type="fos_decision",
        citation_code="DRN-4829104",
        title="Delayed bank complaint handling and FOS referral rights",
        effective_date="2024-05-15",
        source_url="https://www.financial-ombudsman.org.uk/decision/DRN-4829104",
    ),
)


class MockRetrieverProvider:
    """CPU-only mock retriever conforming to ``RetrieverProvider``."""

    def __init__(self, *, step_delay_ms: int = 10) -> None:
        self._step_delay_ms = max(0, step_delay_ms)

    async def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        filters: dict[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return deterministic UK banking regulation chunks matching query and filters."""
        if self._step_delay_ms > 0:
            await asyncio.sleep(self._step_delay_ms / 1000.0)

        if top_k <= 0:
            return []

        candidates = list(_MOCK_CORPUS)
        if filters:
            candidates = [
                chunk
                for chunk in candidates
                if all(getattr(chunk, key, None) == value for key, value in filters.items())
            ]

        query_terms = {term for term in query.lower().split() if len(term) > 2}

        def _rank(chunk: RetrievedChunk) -> tuple[int, float]:
            haystack = f"{chunk.citation_code} {chunk.title} {chunk.text}".lower()
            overlap = sum(1 for term in query_terms if term in haystack)
            return (overlap, chunk.score)

        candidates.sort(key=_rank, reverse=True)
        return candidates[:top_k]
