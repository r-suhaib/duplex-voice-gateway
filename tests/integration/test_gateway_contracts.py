"""Integration tests for WebSocket streaming, batch REST audio, health probes, and logging."""

import io
import json
import sys
import tempfile
import uuid
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

_VOICE_GATEWAY_ROOT = str(Path(__file__).resolve().parents[2] / "services" / "voice-gateway")
if _VOICE_GATEWAY_ROOT not in sys.path:
    sys.path.insert(0, _VOICE_GATEWAY_ROOT)

from app.container import build_provider_registry  # noqa: E402
from app.main import create_app  # noqa: E402

from shared.config import Settings  # noqa: E402
from shared.contracts import (  # noqa: E402
    SERVER_EVENT_ADAPTER,
    BatchTranscribeResponse,
    ControlInterruptEvent,
    ErrorEvent,
    LlmTokenEvent,
    MetricsTurnSummaryEvent,
    RagContextReadyEvent,
    SttFinalEvent,
    SttPartialEvent,
    TtsAudioMetaEvent,
    VadSpeechEndEvent,
    VadSpeechStartEvent,
)


def _make_test_client(*, inference_mode: str = "mock") -> TestClient:
    """Build a TestClient backed by a fresh app with zero mock step delay."""
    settings = Settings(
        APP_ENV="local",
        INFERENCE_MODE=inference_mode,  # type: ignore[arg-type]
        MOCK_STEP_DELAY_MS=0,
        LOG_LEVEL="INFO",
    )
    providers = build_provider_registry(settings)
    app = create_app(settings=settings, providers=providers)
    return TestClient(app)


def _encode_sine_audio(
    *,
    container_format: str,
    codec: str,
    sample_rate: int,
    duration_seconds: float = 0.2,
) -> bytes:
    """Synthesize a short mono sine wave strictly in memory using PyAV."""
    num_samples = int(sample_rate * duration_seconds)
    t = np.linspace(0.0, duration_seconds, num_samples, endpoint=False)
    samples = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype(np.int16)

    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format=container_format) as container:
        stream = container.add_stream(codec, rate=sample_rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = sample_rate
        frame.pts = 0
        frame.time_base = Fraction(1, sample_rate)
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def _is_valid_uuid4(value: str) -> bool:
    try:
        parsed = uuid.UUID(value, version=4)
    except ValueError:
        return False
    return str(parsed) == value


def test_health_live_and_ready() -> None:
    """Health probes return expected status payloads and X-Trace-ID header."""
    with _make_test_client() as client:
        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json() == {"status": "alive"}
        assert _is_valid_uuid4(live.headers["X-Trace-ID"])

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json() == {
            "status": "ready",
            "inference_mode": "mock",
            "providers": {
                "stt": "ok",
                "retriever": "ok",
                "llm": "ok",
                "tts": "ok",
            },
        }
        assert _is_valid_uuid4(ready.headers["X-Trace-ID"])


def test_health_ready_returns_503_when_degraded() -> None:
    """Readiness probe reports 503 degraded if provider registry is missing."""
    with _make_test_client() as client:
        client.app.state.providers = None  # type: ignore[attr-defined]
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        body = ready.json()
        assert body["status"] == "degraded"
        assert body["inference_mode"] == "mock"
        assert all(state == "unavailable" for state in body["providers"].values())


def test_websocket_full_turn_round_trip() -> None:
    """WS /v1/voice/stream emits the full typed event sequence and binary 24 kHz PCM."""
    pcm_frame = b"\x00\x00" * 512  # 1024 bytes = 32 ms @ 16 kHz mono s16le

    with _make_test_client() as client, client.websocket_connect("/v1/voice/stream") as ws:
        ws.send_json(
            {
                "type": "session.start",
                "session_id": "sess-001",
                "language_hint": "en",
                "client_type": "web",
            }
        )
        for _ in range(5):
            ws.send_bytes(pcm_frame)
        ws.send_json({"type": "session.stop"})

        events = []
        audio_chunks: list[bytes] = []
        saw_tts_meta = False

        while True:
            message = ws.receive()
            if "text" in message and message["text"] is not None:
                event = SERVER_EVENT_ADAPTER.validate_json(message["text"])
                events.append(event)
                if isinstance(event, TtsAudioMetaEvent):
                    saw_tts_meta = True
                    assert event.sample_rate == 24000
                    assert event.channels == 1
                    assert event.encoding == "pcm_s16le"
                if isinstance(event, MetricsTurnSummaryEvent):
                    break
            elif "bytes" in message and message["bytes"] is not None:
                assert saw_tts_meta, "Binary PCM frames must follow tts.audio_meta"
                audio_chunks.append(message["bytes"])

    event_types = [e.type for e in events]
    assert event_types[0] == "vad.speech_start"
    assert event_types[1] == "vad.speech_end"
    assert "stt.partial" in event_types
    assert "stt.final" in event_types
    assert "rag.context_ready" in event_types
    assert "llm.token" in event_types
    assert "tts.audio_meta" in event_types
    assert event_types[-1] == "metrics.turn_summary"

    assert any(isinstance(e, VadSpeechStartEvent) for e in events)
    assert any(isinstance(e, VadSpeechEndEvent) and e.utterance_duration_ms > 0 for e in events)
    assert any(isinstance(e, SttPartialEvent) for e in events)
    assert any(isinstance(e, SttFinalEvent) and e.text for e in events)
    assert any(isinstance(e, RagContextReadyEvent) and len(e.citations) > 0 for e in events)
    assert any(isinstance(e, LlmTokenEvent) and e.is_final for e in events)

    assert len(audio_chunks) > 0
    assert all(len(chunk) > 0 and len(chunk) % 2 == 0 for chunk in audio_chunks)

    trace_ids = {e.trace_id for e in events}
    assert len(trace_ids) == 1
    assert _is_valid_uuid4(next(iter(trace_ids)))


def test_websocket_handles_malformed_json_and_unaligned_binary() -> None:
    """Malformed control frames and odd-byte PCM frames return recoverable ErrorEvents."""
    with _make_test_client() as client, client.websocket_connect("/v1/voice/stream") as ws:
        # 1. Invalid JSON syntax
        ws.send_text("{not valid json")
        err1 = SERVER_EVENT_ADAPTER.validate_json(ws.receive_text())
        assert isinstance(err1, ErrorEvent)
        assert err1.code == "invalid_message"
        assert err1.recoverable is True

        # 2. Unknown event discriminator
        ws.send_json({"type": "session.unknown"})
        err2 = SERVER_EVENT_ADAPTER.validate_json(ws.receive_text())
        assert isinstance(err2, ErrorEvent)
        assert err2.code == "invalid_message"
        assert err2.recoverable is True

        # 3. Odd-byte binary PCM frame
        ws.send_bytes(b"\x01\x02\x03")
        err3 = SERVER_EVENT_ADAPTER.validate_json(ws.receive_text())
        assert isinstance(err3, ErrorEvent)
        assert err3.code == "unaligned_pcm_frame"
        assert err3.recoverable is True

        # Connection must still be alive and respond to session.stop
        ws.send_json({"type": "session.stop"})
        interrupt = SERVER_EVENT_ADAPTER.validate_json(ws.receive_text())
        assert isinstance(interrupt, ControlInterruptEvent)
        assert interrupt.reason == "client_stop"


@pytest.mark.parametrize(
    ("filename", "container_format", "codec", "sample_rate", "content_type"),
    [
        ("sample.wav", "wav", "pcm_s16le", 16000, "audio/wav"),
        ("sample.opus", "ogg", "libopus", 48000, "audio/ogg"),
    ],
)
def test_batch_transcribe_in_memory_zero_disk(
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    container_format: str,
    codec: str,
    sample_rate: int,
    content_type: str,
) -> None:
    """POST /v1/audio/transcribe decodes .wav and .opus strictly in RAM with zero temp files."""
    payload = _encode_sine_audio(
        container_format=container_format,
        codec=codec,
        sample_rate=sample_rate,
        duration_seconds=0.25,
    )

    def _forbid_disk(*args: object, **kwargs: object) -> None:
        raise AssertionError("Disk temp file creation is forbidden for customer audio.")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", _forbid_disk)
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", _forbid_disk)
    monkeypatch.setattr(tempfile, "mkstemp", _forbid_disk)

    with _make_test_client() as client:
        response = client.post(
            "/v1/audio/transcribe",
            files={"file": (filename, payload, content_type)},
            data={"language_hint": "en"},
        )

    assert response.status_code == 200
    parsed = BatchTranscribeResponse.model_validate(response.json())
    assert parsed.trace_id == response.headers["X-Trace-ID"]
    assert _is_valid_uuid4(parsed.trace_id)
    assert parsed.text
    assert parsed.audio_duration_ms > 0
    assert parsed.processing_ms >= 0


def test_batch_transcribe_validation_and_zero_disk_over_1mb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported formats return 415, corrupt files return 400, and >1MB/>10MB never spill."""

    def _forbid_rollover(*args: object, **kwargs: object) -> None:
        raise AssertionError("SpooledTemporaryFile spilled to disk during multipart parsing.")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", _forbid_rollover)

    with _make_test_client() as client:
        # Unsupported extension -> 415
        bad_ext = client.post(
            "/v1/audio/transcribe",
            files={"file": ("clip.mp3", b"dummy", "audio/mpeg")},
        )
        assert bad_ext.status_code == 415

        # 2 MB corrupt WAV (> Starlette's default 1 MB spool size) -> 400 with zero rollover
        two_mb = client.post(
            "/v1/audio/transcribe",
            files={"file": ("two_mb.wav", b"\x00" * (2 * 1024 * 1024), "audio/wav")},
        )
        assert two_mb.status_code == 400

        # 11 MB upload (> 10 MB cap) -> 413 with zero rollover
        eleven_mb = client.post(
            "/v1/audio/transcribe",
            files={"file": ("huge.wav", b"\x00" * (11 * 1024 * 1024), "audio/wav")},
        )
        assert eleven_mb.status_code == 413


def test_structlog_emits_json_with_trace_id_for_http_and_ws(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both HTTP and WebSocket handlers emit JSON log lines containing a UUID4 trace_id."""
    with _make_test_client() as client:
        response = client.get("/health/live")
        assert response.status_code == 200
        http_trace_id = response.headers["X-Trace-ID"]

        with client.websocket_connect("/v1/voice/stream") as ws:
            ws.send_json({"type": "session.stop"})
            interrupt = SERVER_EVENT_ADAPTER.validate_json(ws.receive_text())
            assert isinstance(interrupt, ControlInterruptEvent)
            ws_trace_id = interrupt.trace_id

    captured_lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    json_records = []
    for line in captured_lines:
        try:
            json_records.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    assert any(rec.get("trace_id") == http_trace_id for rec in json_records)
    assert any(rec.get("trace_id") == ws_trace_id for rec in json_records)
