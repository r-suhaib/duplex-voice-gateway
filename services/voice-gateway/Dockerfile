# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1: Builder — compile/collect wheels for runtime dependencies
# ==============================================================================
FROM python:3.11-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        pkg-config \
        libavformat-dev \
        libavcodec-dev \
        libavdevice-dev \
        libavutil-dev \
        libswresample-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Export locked runtime dependencies from uv.lock and build wheels into /wheels
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir "uv>=0.6,<1" \
    && uv export --frozen --no-dev --no-emit-project --format requirements.txt -o /tmp/requirements.txt \
    && pip wheel --wheel-dir /wheels -r /tmp/requirements.txt


# ==============================================================================
# Stage 2: Runtime — minimal non-root image with runtime libav* libraries only
# ==============================================================================
FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app:/app/services/voice-gateway

# Runtime shared libraries required by PyAV (.wav, .m4a, .opus decoding)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libavformat59 \
        libavcodec59 \
        libavdevice59 \
        libavutil57 \
        libswresample4 \
    && rm -rf /var/lib/apt/lists/*

# Create dedicated non-root user (UID/GID 10001)
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home appuser

# Install pre-built wheels from builder stage
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels /wheels/*.whl \
    && rm -rf /wheels

WORKDIR /app

# Copy shared contracts/config and voice-gateway service code
COPY --chown=10001:10001 shared/ /app/shared/
COPY --chown=10001:10001 services/voice-gateway/ /app/services/voice-gateway/

USER 10001:10001

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
