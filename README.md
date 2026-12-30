# Duplex Voice Gateway

Self-hosted, real-time, full-duplex **UK Financial Regulation & Banking Support Voice AI Agent** (`Audio → STT → Hybrid RAG → LLM → TTS`).

The gateway uses a Hexagonal (Ports & Adapters) architecture so the full WebSocket streaming protocol, REST batch transcription, Docker Compose stack, and CI quality gates run locally on CPU (`INFERENCE_MODE=mock`) before GPU inference services (`faster-whisper`, `BGE-M3`, `vLLM`, `Kokoro-82M`) are layered on.

## High-Level Architecture

```mermaid
flowchart LR
    Client["Web / Mobile / Enterprise Client"]

    subgraph VoiceNet["Docker network: voice-net"]
        GW["voice-gateway (:8000)<br/>FastAPI WS + REST"]
        STT["STTProvider<br/>(mock / live)"]
        RAG["RetrieverProvider<br/>(mock / live)"]
        LLM["LLMStreamProvider<br/>(mock / live)"]
        TTS["TTSStreamProvider<br/>(mock / live)"]
        Qdrant[("Qdrant (:6333)<br/>uk_banking_regulation")]
        Prom["Prometheus (:9090)"]
        Grafana["Grafana (:3000)"]
    end

    Client -- "WS /v1/voice/stream<br/>POST /v1/audio/transcribe" --> GW
    GW --> STT
    GW --> RAG
    GW --> LLM
    GW --> TTS
    RAG --> Qdrant
    Prom -. "scrape /metrics" .-> GW
    Grafana --> Prom
```

## Quickstart

### Prerequisites
- Python `>=3.11` and [`uv`](https://docs.astral.sh/uv/)
- Docker & Docker Compose v2

### 1. Configure environment & install dev dependencies

```bash
cp .env.example .env
make install
```

### 2. Start the local stack

```bash
make up-local
```

This builds and starts all four services on the isolated `voice-net` bridge network:

| Service | Host Port | Purpose | Health Endpoint |
| --- | --- | --- | --- |
| `voice-gateway` | `8000` | FastAPI WebSocket & REST voice gateway (`INFERENCE_MODE=mock`) | `http://localhost:8000/health/ready` |
| `qdrant` | `6333` | Vector database (`qdrant_data` volume) | `http://localhost:6333/readyz` |
| `prometheus` | `9090` | Metrics scraper (`infra/prometheus/prometheus.yml`) | `http://localhost:9090/-/healthy` |
| `grafana` | `3000` | Dashboards (`grafana_data` volume) | `http://localhost:3000/api/health` |

> **Note:** The `/metrics` route on `voice-gateway` is added in a later observability ticket; Prometheus will show the target as down/404 until then.

### 3. Run the end-to-end smoke test

```bash
make smoke
```

This runs `scripts/smoke_test_local.py`, which:
1. Polls `GET /health/ready` and Qdrant `GET /readyz` until healthy.
2. Connects to `ws://localhost:8000/v1/voice/stream`, sends `session.start`, streams 32 synthetic `16 kHz` mono PCM frames (`1024` bytes each), sends `session.stop`, and asserts receipt of `stt.final`, `rag.context_ready`, `llm.token`, `tts.audio_meta`, and non-empty binary PCM audio.
3. Uploads an in-memory `.wav` payload to `POST /v1/audio/transcribe` and asserts `200 OK` with non-empty `text`.

### 4. Run tests & quality checks

```bash
make lint       # ruff check + ruff format --check
make typecheck  # mypy across shared, voice-gateway, rag-indexer
make test       # unit tests (pytest tests/unit)
```

To run integration tests locally:

```bash
uv run pytest tests/integration
```

GitHub Actions (`.github/workflows/ci.yml`) runs these fast checks in the `quality` job first, then runs the containerized Docker Compose `smoke-test` job (`INFERENCE_MODE=mock`) with Buildx layer caching, failure diagnostics, and automatic teardown.

### 5. Stop the stack

```bash
make down
```

## API Endpoints

- `GET /health/live` — Liveness probe (`{"status": "alive"}`).
- `GET /health/ready` — Readiness probe reflecting `INFERENCE_MODE` and provider wiring.
- `WS /v1/voice/stream` — Bi-directional streaming voice endpoint accepting interleaved JSON control frames (`session.start`, `session.stop`) and binary `16 kHz`, 16-bit mono PCM frames (`1024` bytes / `32 ms`), returning typed JSON events and `24 kHz` binary PCM audio.
- `POST /v1/audio/transcribe` — Multipart upload (`.wav`, `.m4a`, `.opus`, max 10 MB) decoded strictly in memory via `PyAV` with zero disk writes.

## Environment Variables

All defaults live in [`.env.example`](.env.example) and are validated by [`shared/config.py`](shared/config.py).

| Variable | Default | Description |
| --- | --- | --- |
| `APP_ENV` | `local` | Runtime environment: `local`, `staging`, or `production`. |
| `INFERENCE_MODE` | `mock` | Inference backend mode: `mock` (CPU dev) or `live` (GPU). |
| `MOCK_STEP_DELAY_MS` | `10` | Simulated delay per streamed chunk (ms) in mock mode. |
| `LOG_LEVEL` | `INFO` | Structured log level: `DEBUG`, `INFO`, `WARNING`, or `ERROR`. |
| `AUDIO_SAMPLE_RATE` | `16000` | Input PCM sample rate (Hz). |
| `AUDIO_CHANNELS` | `1` | Input audio channels (1 = mono, 2 = stereo). |
| `AUDIO_SAMPLE_WIDTH_BYTES` | `2` | Input PCM sample width in bytes (2 = 16-bit signed LE). |
| `AUDIO_FRAME_MS` | `32` | Binary WebSocket frame duration in ms (`512` samples = `1024` bytes). |
| `MAX_UTTERANCE_SECONDS` | `30` | Hard cap on a single utterance buffer length in seconds. |
| `MODEL_CACHE_DIR` | `/workspace/models` | Local directory for cached model weights. |
| `HF_HUB_OFFLINE` | `false` | Enforce offline Hugging Face Hub loading (set `true` in GPU prod). |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant base URL (overridden to `http://qdrant:6333` inside Docker Compose). |
| `QDRANT_COLLECTION` | `uk_banking_regulation` | Target Qdrant collection name. |
