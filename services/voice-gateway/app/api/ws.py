"""Bi-directional WebSocket streaming endpoint for full-duplex voice turns."""

import asyncio
import json
import time
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.container import ProviderRegistry
from app.core.logging import bind_trace_context, clear_trace_context, get_logger, new_trace_id
from shared.config import Settings
from shared.contracts import (
    CLIENT_MESSAGE_ADAPTER,
    CitationSummary,
    ControlInterruptEvent,
    ErrorEvent,
    LlmTokenEvent,
    MetricsTurnSummaryEvent,
    RagContextReadyEvent,
    ServerEvent,
    SessionStartMessage,
    SessionStopMessage,
    SttFinalEvent,
    SttPartialEvent,
    TtsAudioMetaEvent,
    VadSpeechEndEvent,
    VadSpeechStartEvent,
)

logger = get_logger(__name__)

router = APIRouter(tags=["voice"])


def _now_ms() -> int:
    """Return current Unix epoch timestamp in milliseconds."""
    return int(time.time() * 1000)


async def _send_event(websocket: WebSocket, event: ServerEvent) -> None:
    """Serialize and send a typed Pydantic server event as a JSON text frame."""
    await websocket.send_text(event.model_dump_json())


async def _run_voice_turn(
    websocket: WebSocket,
    *,
    providers: ProviderRegistry,
    settings: Settings,
    trace_id: str,
    turn_id: str,
    pcm_buffer: bytes,
    language_hint: str | None,
    conversation_history: list[dict[str, str]],
    cancel_event: asyncio.Event,
) -> None:
    """Execute one end-to-end turn across STT, RAG, LLM, and TTS providers."""
    turn_started = time.perf_counter()
    bytes_per_second = (
        settings.AUDIO_SAMPLE_RATE * settings.AUDIO_CHANNELS * settings.AUDIO_SAMPLE_WIDTH_BYTES
    )
    utterance_duration_ms = (len(pcm_buffer) / bytes_per_second) * 1000.0

    await _send_event(
        websocket,
        VadSpeechStartEvent(trace_id=trace_id, turn_id=turn_id, timestamp_ms=_now_ms()),
    )
    await _send_event(
        websocket,
        VadSpeechEndEvent(
            trace_id=trace_id,
            turn_id=turn_id,
            timestamp_ms=_now_ms(),
            utterance_duration_ms=utterance_duration_ms,
        ),
    )

    # STT stage
    stt_started = time.perf_counter()
    partial = await providers.stt.transcribe(
        memoryview(pcm_buffer),
        language_hint=language_hint,
        is_final=False,
    )
    await _send_event(
        websocket,
        SttPartialEvent(
            trace_id=trace_id,
            turn_id=turn_id,
            timestamp_ms=_now_ms(),
            text=partial.text,
            detected_language=partial.detected_language,
        ),
    )

    final = await providers.stt.transcribe(
        memoryview(pcm_buffer),
        language_hint=language_hint,
        is_final=True,
    )
    stt_ms = (time.perf_counter() - stt_started) * 1000.0
    await _send_event(
        websocket,
        SttFinalEvent(
            trace_id=trace_id,
            turn_id=turn_id,
            timestamp_ms=_now_ms(),
            text=final.text,
            detected_language=final.detected_language,
            confidence=final.confidence,
            translated_text=final.translated_text,
        ),
    )

    # RAG stage
    rag_started = time.perf_counter()
    chunks = await providers.retriever.search(final.text)
    rag_ms = (time.perf_counter() - rag_started) * 1000.0
    citations = [
        CitationSummary(
            chunk_id=chunk.chunk_id,
            source_type=chunk.source_type,
            citation_code=chunk.citation_code,
            title=chunk.title,
            score=chunk.score,
            effective_date=chunk.effective_date,
            source_url=chunk.source_url,
        )
        for chunk in chunks
    ]
    await _send_event(
        websocket,
        RagContextReadyEvent(
            trace_id=trace_id,
            turn_id=turn_id,
            timestamp_ms=_now_ms(),
            citations=citations,
            prefetch_hit=False,
        ),
    )

    # LLM streaming stage
    llm_started = time.perf_counter()
    llm_ttft_ms: float | None = None
    reply_tokens: list[str] = []
    async for token in providers.llm.stream_reply(
        final.text,
        chunks,
        conversation_history,
        cancel_event=cancel_event,
    ):
        if llm_ttft_ms is None:
            llm_ttft_ms = (time.perf_counter() - llm_started) * 1000.0
        reply_tokens.append(token)
        await _send_event(
            websocket,
            LlmTokenEvent(
                trace_id=trace_id,
                turn_id=turn_id,
                timestamp_ms=_now_ms(),
                token=token,
                is_final=False,
            ),
        )

    await _send_event(
        websocket,
        LlmTokenEvent(
            trace_id=trace_id,
            turn_id=turn_id,
            timestamp_ms=_now_ms(),
            token="",
            is_final=True,
        ),
    )
    reply_text = "".join(reply_tokens).strip()

    # TTS streaming stage
    tts_started = time.perf_counter()
    tts_ttfb_ms: float | None = None
    await _send_event(
        websocket,
        TtsAudioMetaEvent(
            trace_id=trace_id,
            turn_id=turn_id,
            timestamp_ms=_now_ms(),
            sample_rate=24000,
            channels=1,
            encoding="pcm_s16le",
            sentence_index=0,
        ),
    )
    if reply_text:
        async for audio_chunk in providers.tts.synthesize_stream(
            reply_text,
            cancel_event=cancel_event,
        ):
            if tts_ttfb_ms is None:
                tts_ttfb_ms = (time.perf_counter() - tts_started) * 1000.0
            await websocket.send_bytes(audio_chunk)

    mouth_to_ear_ms = (time.perf_counter() - turn_started) * 1000.0

    conversation_history.append({"role": "user", "content": final.text})
    if reply_text:
        conversation_history.append({"role": "assistant", "content": reply_text})

    await _send_event(
        websocket,
        MetricsTurnSummaryEvent(
            trace_id=trace_id,
            turn_id=turn_id,
            timestamp_ms=_now_ms(),
            stt_ms=stt_ms,
            rag_ms=rag_ms,
            llm_ttft_ms=llm_ttft_ms or 0.0,
            tts_ttfb_ms=tts_ttfb_ms or 0.0,
            mouth_to_ear_ms=mouth_to_ear_ms,
        ),
    )


@router.websocket("/v1/voice/stream")
async def voice_stream(websocket: WebSocket) -> None:
    """Bi-directional WebSocket accepting 16 kHz PCM frames and JSON control messages."""
    await websocket.accept()
    trace_id = new_trace_id()
    current_turn_id = str(uuid.uuid4())
    settings: Settings = websocket.app.state.settings
    providers: ProviderRegistry = websocket.app.state.providers

    max_buffer_bytes = (
        settings.AUDIO_SAMPLE_RATE
        * settings.AUDIO_CHANNELS
        * settings.AUDIO_SAMPLE_WIDTH_BYTES
        * settings.MAX_UTTERANCE_SECONDS
    )

    session_id: str | None = None
    language_hint: str | None = None
    audio_buffer = bytearray()
    conversation_history: list[dict[str, str]] = []
    cancel_event = asyncio.Event()

    bind_trace_context(trace_id=trace_id)
    logger.info("ws_connected", path="/v1/voice/stream")

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            text_data = message.get("text")
            if text_data is not None:
                try:
                    raw_payload = json.loads(text_data)
                    parsed = CLIENT_MESSAGE_ADAPTER.validate_python(raw_payload)
                except (json.JSONDecodeError, ValidationError) as exc:
                    logger.warning("ws_invalid_control_message", error=str(exc))
                    await _send_event(
                        websocket,
                        ErrorEvent(
                            trace_id=trace_id,
                            turn_id=current_turn_id,
                            timestamp_ms=_now_ms(),
                            code="invalid_message",
                            message="Malformed or invalid JSON control frame.",
                            recoverable=True,
                        ),
                    )
                    continue

                if isinstance(parsed, SessionStartMessage):
                    session_id = parsed.session_id
                    language_hint = parsed.language_hint
                    bind_trace_context(trace_id=trace_id, session_id=session_id)
                    logger.info(
                        "ws_session_started",
                        session_id=session_id,
                        client_type=parsed.client_type,
                        language_hint=language_hint,
                    )
                elif isinstance(parsed, SessionStopMessage):
                    if audio_buffer:
                        turn_pcm = bytes(audio_buffer)
                        audio_buffer.clear()
                        cancel_event.clear()
                        await _run_voice_turn(
                            websocket,
                            providers=providers,
                            settings=settings,
                            trace_id=trace_id,
                            turn_id=current_turn_id,
                            pcm_buffer=turn_pcm,
                            language_hint=language_hint,
                            conversation_history=conversation_history,
                            cancel_event=cancel_event,
                        )
                        current_turn_id = str(uuid.uuid4())
                    else:
                        cancel_event.set()
                        await _send_event(
                            websocket,
                            ControlInterruptEvent(
                                trace_id=trace_id,
                                turn_id=current_turn_id,
                                timestamp_ms=_now_ms(),
                                reason="client_stop",
                            ),
                        )
                    logger.info("ws_session_stopped", session_id=session_id)
                continue

            binary_data = message.get("bytes")
            if binary_data is not None:
                if len(binary_data) % settings.AUDIO_SAMPLE_WIDTH_BYTES != 0:
                    logger.warning("ws_unaligned_audio_frame", num_bytes=len(binary_data))
                    await _send_event(
                        websocket,
                        ErrorEvent(
                            trace_id=trace_id,
                            turn_id=current_turn_id,
                            timestamp_ms=_now_ms(),
                            code="unaligned_pcm_frame",
                            message=(
                                "Binary PCM frame length must be a multiple of "
                                f"{settings.AUDIO_SAMPLE_WIDTH_BYTES} bytes."
                            ),
                            recoverable=True,
                        ),
                    )
                    continue

                if len(audio_buffer) + len(binary_data) > max_buffer_bytes:
                    logger.warning(
                        "ws_utterance_buffer_limit_exceeded",
                        buffered_bytes=len(audio_buffer),
                        max_buffer_bytes=max_buffer_bytes,
                    )
                    await _send_event(
                        websocket,
                        ErrorEvent(
                            trace_id=trace_id,
                            turn_id=current_turn_id,
                            timestamp_ms=_now_ms(),
                            code="buffer_limit_exceeded",
                            message=(
                                "Utterance buffer exceeded MAX_UTTERANCE_SECONDS "
                                f"({settings.MAX_UTTERANCE_SECONDS}s)."
                            ),
                            recoverable=True,
                        ),
                    )
                    continue

                audio_buffer.extend(binary_data)
    except WebSocketDisconnect:
        logger.info("ws_disconnected", session_id=session_id)
    finally:
        cancel_event.set()
        clear_trace_context()
