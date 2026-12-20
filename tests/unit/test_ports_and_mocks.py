"""Unit tests for hexagonal provider ports, mock adapters, and DI container."""

import asyncio
import sys
import time
from pathlib import Path

import pytest

_VOICE_GATEWAY_ROOT = str(Path(__file__).resolve().parents[2] / "services" / "voice-gateway")
if _VOICE_GATEWAY_ROOT not in sys.path:
    sys.path.insert(0, _VOICE_GATEWAY_ROOT)

from app.adapters.mock import (  # noqa: E402
    MockLLMStreamProvider,
    MockRetrieverProvider,
    MockSTTProvider,
    MockTTSStreamProvider,
)
from app.container import ProviderRegistry, build_provider_registry  # noqa: E402
from app.ports import (  # noqa: E402
    LLMStreamProvider,
    RetrieverProvider,
    STTProvider,
    TranscriptResult,
    TTSStreamProvider,
)

from shared.config import Settings  # noqa: E402


def test_mock_adapters_satisfy_runtime_checkable_protocols() -> None:
    assert isinstance(MockSTTProvider(), STTProvider)
    assert isinstance(MockRetrieverProvider(), RetrieverProvider)
    assert isinstance(MockLLMStreamProvider(), LLMStreamProvider)
    assert isinstance(MockTTSStreamProvider(), TTSStreamProvider)


async def test_mock_stt_accepts_memoryview_and_language_hint() -> None:
    stt = MockSTTProvider(step_delay_ms=0)
    pcm = memoryview(b"\x00\x00" * 512)  # 1024 bytes = 32 ms @ 16 kHz mono 16-bit

    result = await stt.transcribe(pcm, is_final=True)
    assert isinstance(result, TranscriptResult)
    assert result.text
    assert result.is_final is True
    assert result.detected_language == "en"
    assert result.translated_text is None
    assert 0.0 <= result.confidence <= 1.0
    assert result.latency_ms >= 0.0

    multilingual = await stt.transcribe(pcm, language_hint="ur", is_final=False)
    assert multilingual.detected_language == "ur"
    assert multilingual.is_final is False
    assert multilingual.translated_text == multilingual.text


async def test_mock_stt_handles_empty_buffer() -> None:
    stt = MockSTTProvider(step_delay_ms=0)
    result = await stt.transcribe(memoryview(b""))
    assert result.text == ""
    assert result.translated_text is None


async def test_mock_retriever_returns_valid_citation_metadata_and_filters() -> None:
    retriever = MockRetrieverProvider(step_delay_ms=0)

    chunks = await retriever.search("FCA complaint eight weeks DISP", top_k=3)
    assert len(chunks) == 3
    for chunk in chunks:
        assert chunk.chunk_id
        assert chunk.text
        assert chunk.citation_code
        assert chunk.title
        assert chunk.source_type in ("fca_handbook", "fos_decision")
        assert chunk.source_url.startswith("https://")
    assert chunks[0].citation_code == "DISP 1.4.1R"

    fos_only = await retriever.search(
        "complaint delayed",
        top_k=5,
        filters={"source_type": "fos_decision"},
    )
    assert len(fos_only) == 1
    assert fos_only[0].citation_code == "DRN-4829104"
    assert fos_only[0].effective_date is not None

    assert await retriever.search("anything", top_k=0) == []


async def test_mock_llm_streams_cited_reply() -> None:
    retriever = MockRetrieverProvider(step_delay_ms=0)
    chunks = await retriever.search("affordability CONC 5B", top_k=1)

    llm = MockLLMStreamProvider(step_delay_ms=0)
    cancel_event = asyncio.Event()
    tokens = [
        token
        async for token in llm.stream_reply(
            "Tell me about affordability checks",
            chunks,
            [{"role": "user", "content": "Hello"}],
            cancel_event=cancel_event,
        )
    ]

    assert len(tokens) > 5
    full_reply = "".join(tokens)
    assert chunks[0].citation_code in full_reply


async def test_mock_llm_cancels_within_50ms() -> None:
    llm = MockLLMStreamProvider(step_delay_ms=20)
    cancel_event = asyncio.Event()
    tokens: list[str] = []
    cancel_triggered_at = 0.0

    async for token in llm.stream_reply(
        "How long do complaints take?",
        [],
        [],
        cancel_event=cancel_event,
    ):
        tokens.append(token)
        if len(tokens) == 2:
            cancel_triggered_at = time.perf_counter()
            cancel_event.set()

    elapsed_ms = (time.perf_counter() - cancel_triggered_at) * 1000.0
    assert len(tokens) == 2
    assert elapsed_ms < 50.0


async def test_mock_llm_respects_pre_set_cancel_event() -> None:
    llm = MockLLMStreamProvider(step_delay_ms=10)
    cancel_event = asyncio.Event()
    cancel_event.set()

    tokens = [token async for token in llm.stream_reply("Hi", [], [], cancel_event=cancel_event)]
    assert tokens == []


async def test_mock_tts_streams_valid_24khz_pcm_and_cancels_within_50ms() -> None:
    tts = MockTTSStreamProvider(step_delay_ms=20, sample_rate=24000, chunk_duration_ms=40)
    expected_chunk_bytes = (24000 * 40 // 1000) * 2  # 16-bit mono = 2 bytes per sample

    cancel_event = asyncio.Event()
    chunks: list[bytes] = []
    cancel_triggered_at = 0.0

    async for audio_chunk in tts.synthesize_stream(
        "Under FCA DISP 1.4 rules your bank has eight weeks to issue a final response.",
        voice="af_bella",
        cancel_event=cancel_event,
    ):
        assert len(audio_chunk) == expected_chunk_bytes
        assert len(audio_chunk) % 2 == 0
        chunks.append(audio_chunk)
        if len(chunks) == 2:
            cancel_triggered_at = time.perf_counter()
            cancel_event.set()

    elapsed_ms = (time.perf_counter() - cancel_triggered_at) * 1000.0
    assert len(chunks) == 2
    assert elapsed_ms < 50.0


async def test_mock_tts_handles_empty_text() -> None:
    tts = MockTTSStreamProvider(step_delay_ms=0)
    chunks = [chunk async for chunk in tts.synthesize_stream("   ", cancel_event=asyncio.Event())]
    assert chunks == []


def test_build_provider_registry_mock_and_live_modes() -> None:
    mock_settings = Settings(_env_file=None, INFERENCE_MODE="mock", MOCK_STEP_DELAY_MS=5)  # type: ignore[call-arg]
    registry = build_provider_registry(mock_settings)

    assert isinstance(registry, ProviderRegistry)
    assert isinstance(registry.stt, STTProvider)
    assert isinstance(registry.retriever, RetrieverProvider)
    assert isinstance(registry.llm, LLMStreamProvider)
    assert isinstance(registry.tts, TTSStreamProvider)

    live_settings = Settings(_env_file=None, INFERENCE_MODE="live")  # type: ignore[call-arg]
    with pytest.raises(NotImplementedError, match="INFERENCE_MODE='live'"):
        build_provider_registry(live_settings)
