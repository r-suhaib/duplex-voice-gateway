"""End-to-end smoke test against the running local Docker Compose stack."""

from __future__ import annotations

import asyncio
import io
import json
import math
import struct
import sys
import time
import uuid
import wave

import httpx
import websockets

GATEWAY_HTTP_URL = "http://localhost:8000"
GATEWAY_WS_URL = "ws://localhost:8000/v1/voice/stream"
QDRANT_READY_URL = "http://localhost:6333/readyz"

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
FRAME_COUNT = 32
FRAME_BYTES = 1024  # 512 samples * 2 bytes = 32 ms @ 16 kHz mono PCM

HEALTH_TIMEOUT_SECONDS = 60.0
HEALTH_POLL_INTERVAL_SECONDS = 1.0
WS_RECEIVE_TIMEOUT_SECONDS = 30.0


def _generate_pcm16_sine(num_samples: int, frequency_hz: float = 440.0) -> bytes:
    """Generate 16-bit signed little-endian mono PCM sine wave bytes."""
    amplitude = 8000
    samples = [
        int(amplitude * math.sin(2.0 * math.pi * frequency_hz * i / SAMPLE_RATE))
        for i in range(num_samples)
    ]
    return struct.pack(f"<{num_samples}h", *samples)


def _generate_wav_bytes(duration_seconds: float = 1.0) -> bytes:
    """Generate an in-memory 16 kHz mono PCM .wav payload."""
    num_samples = int(SAMPLE_RATE * duration_seconds)
    pcm = _generate_pcm16_sine(num_samples)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm)
    return buffer.getvalue()


async def wait_for_healthy(client: httpx.AsyncClient, url: str, name: str) -> None:
    """Poll a readiness endpoint until it returns HTTP 200 or times out."""
    deadline = time.monotonic() + HEALTH_TIMEOUT_SECONDS
    last_error = "no response"
    while time.monotonic() < deadline:
        try:
            response = await client.get(url, timeout=5.0)
            if response.status_code == 200:
                print(f"[PASS] {name} ready ({url})")
                return
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        await asyncio.sleep(HEALTH_POLL_INTERVAL_SECONDS)
    raise RuntimeError(
        f"{name} did not become healthy within {HEALTH_TIMEOUT_SECONDS}s ({url}): {last_error}"
    )


async def check_websocket_stream() -> None:
    """Stream 1s of synthetic PCM over WS and assert full turn events + audio bytes."""
    total_samples = (FRAME_COUNT * FRAME_BYTES) // SAMPLE_WIDTH_BYTES
    pcm_data = _generate_pcm16_sine(total_samples)

    seen_events: set[str] = set()
    llm_token_count = 0
    binary_audio_bytes = 0

    async with websockets.connect(GATEWAY_WS_URL, open_timeout=10.0) as ws:
        start_msg = {
            "type": "session.start",
            "session_id": f"smoke-{uuid.uuid4().hex[:8]}",
            "language_hint": "en",
            "client_type": "web",
        }
        await ws.send(json.dumps(start_msg))

        for index in range(FRAME_COUNT):
            offset = index * FRAME_BYTES
            frame = pcm_data[offset : offset + FRAME_BYTES]
            await ws.send(frame)

        await ws.send(json.dumps({"type": "session.stop"}))

        deadline = time.monotonic() + WS_RECEIVE_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            remaining = max(0.1, deadline - time.monotonic())
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            if isinstance(raw, bytes):
                binary_audio_bytes += len(raw)
                continue

            event = json.loads(raw)
            event_type = event.get("type")
            if isinstance(event_type, str):
                seen_events.add(event_type)
            if event_type == "llm.token":
                llm_token_count += 1
            elif event_type == "error":
                raise RuntimeError(f"WebSocket returned error event: {event}")
            elif event_type == "metrics.turn_summary":
                break

    required_events = {"stt.final", "rag.context_ready", "llm.token", "tts.audio_meta"}
    missing = required_events - seen_events
    if missing:
        raise RuntimeError(f"Missing expected WebSocket events: {sorted(missing)}")
    if llm_token_count < 1:
        raise RuntimeError("Expected at least one llm.token event.")
    if binary_audio_bytes <= 0:
        raise RuntimeError("Expected non-empty binary PCM audio frames.")

    print(
        "[PASS] WebSocket stream round-trip "
        f"(events={sorted(seen_events)}, llm_tokens={llm_token_count}, "
        f"audio_bytes={binary_audio_bytes})"
    )


async def check_batch_transcribe(client: httpx.AsyncClient) -> None:
    """POST an in-memory .wav payload to /v1/audio/transcribe and assert non-empty text."""
    wav_bytes = _generate_wav_bytes(duration_seconds=1.0)
    response = await client.post(
        f"{GATEWAY_HTTP_URL}/v1/audio/transcribe",
        files={"file": ("smoke.wav", wav_bytes, "audio/wav")},
        data={"language_hint": "en"},
        timeout=30.0,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"POST /v1/audio/transcribe failed: HTTP {response.status_code}: {response.text}"
        )

    payload = response.json()
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f"Expected non-empty 'text' in transcription response: {payload}")

    print(f"[PASS] Batch REST transcribe (text={text!r})")


async def main() -> int:
    """Run all local end-to-end smoke checks."""
    async with httpx.AsyncClient() as client:
        await wait_for_healthy(client, f"{GATEWAY_HTTP_URL}/health/ready", "voice-gateway")
        await wait_for_healthy(client, QDRANT_READY_URL, "qdrant")
        await check_websocket_stream()
        await check_batch_transcribe(client)

    print("All local smoke checks passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
