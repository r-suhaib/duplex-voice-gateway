"""Batch REST audio transcription endpoint."""

import time
from collections.abc import AsyncGenerator

from fastapi import APIRouter, HTTPException, Request, status
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from app.container import ProviderRegistry
from app.core.audio import (
    MAX_AUDIO_UPLOAD_BYTES,
    AudioDecodeError,
    AudioPayloadTooLargeError,
    UnsupportedAudioFormatError,
    decode_audio_to_pcm16,
    validate_audio_extension,
)
from app.core.logging import get_logger, new_trace_id
from shared.config import Settings
from shared.contracts import BatchTranscribeResponse

logger = get_logger(__name__)

# Allowance for multipart boundaries, headers, and optional form fields like language_hint.
_MULTIPART_OVERHEAD_BYTES = 64 * 1024
_MAX_MULTIPART_BODY_BYTES = MAX_AUDIO_UPLOAD_BYTES + _MULTIPART_OVERHEAD_BYTES

# Starlette 1.x creates SpooledTemporaryFile(max_size=MultiPartParser.spool_max_size),
# which defaults to 1 MB and spills larger uploads to /tmp before the handler runs.
# Setting this above our bounded multipart body cap guarantees zero disk writes.
MultiPartParser.spool_max_size = _MAX_MULTIPART_BODY_BYTES

router = APIRouter(prefix="/v1/audio", tags=["audio"])

_TRANSCRIBE_OPENAPI_EXTRA = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "language_hint": {"type": "string", "nullable": True},
                    },
                }
            }
        },
    }
}


async def _bounded_request_stream(
    request: Request,
    max_bytes: int,
) -> AsyncGenerator[bytes, None]:
    """Yield request body chunks while aborting immediately if total bytes exceed max_bytes."""
    total_bytes = 0
    async for chunk in request.stream():
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Audio upload exceeds maximum allowed size of {MAX_AUDIO_UPLOAD_BYTES} bytes."
                ),
            )
        yield chunk


@router.post(
    "/transcribe",
    response_model=BatchTranscribeResponse,
    openapi_extra=_TRANSCRIBE_OPENAPI_EXTRA,
)
async def transcribe_audio(request: Request) -> BatchTranscribeResponse:
    """Decode an uploaded audio file in memory and transcribe it via the STT provider."""
    started_at = time.perf_counter()
    trace_id: str = getattr(request.state, "trace_id", None) or new_trace_id()
    settings: Settings = request.app.state.settings
    providers: ProviderRegistry = request.app.state.providers

    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Expected multipart/form-data request.",
        )

    parser = MultiPartParser(
        request.headers,
        _bounded_request_stream(request, _MAX_MULTIPART_BODY_BYTES),
        max_files=1,
        max_fields=2,
    )
    try:
        form = await parser.parse()
    except MultiPartException as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=exc.message,
        ) from exc

    file_item = form.get("file")
    if not isinstance(file_item, UploadFile):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required multipart file field 'file'.",
        )

    raw_hint = form.get("language_hint")
    language_hint = raw_hint if isinstance(raw_hint, str) and raw_hint else None

    try:
        try:
            extension = validate_audio_extension(file_item.filename)
        except UnsupportedAudioFormatError as exc:
            logger.warning(
                "batch_transcribe_rejected_format",
                filename=file_item.filename,
                error=str(exc),
            )
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=str(exc),
            ) from exc

        # Read at most max_bytes + 1 so exact file-size violations return 413 cleanly.
        payload = await file_item.read(MAX_AUDIO_UPLOAD_BYTES + 1)
        if len(payload) > MAX_AUDIO_UPLOAD_BYTES:
            logger.warning(
                "batch_transcribe_rejected_size",
                filename=file_item.filename,
                extension=extension,
                max_bytes=MAX_AUDIO_UPLOAD_BYTES,
            )
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Audio file exceeds maximum allowed size of {MAX_AUDIO_UPLOAD_BYTES} bytes."
                ),
            )
    finally:
        await file_item.close()

    try:
        pcm_bytes, audio_duration_ms = decode_audio_to_pcm16(
            payload,
            target_rate=settings.AUDIO_SAMPLE_RATE,
            max_bytes=MAX_AUDIO_UPLOAD_BYTES,
        )
    except AudioPayloadTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except AudioDecodeError as exc:
        logger.warning(
            "batch_transcribe_decode_failed",
            extension=extension,
            size_bytes=len(payload),
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    result = await providers.stt.transcribe(
        memoryview(pcm_bytes),
        language_hint=language_hint,
        is_final=True,
    )
    processing_ms = (time.perf_counter() - started_at) * 1000.0

    logger.info(
        "batch_transcribe_completed",
        extension=extension,
        size_bytes=len(payload),
        audio_duration_ms=round(audio_duration_ms, 2),
        processing_ms=round(processing_ms, 2),
        detected_language=result.detected_language,
    )

    return BatchTranscribeResponse(
        trace_id=trace_id,
        text=result.text,
        detected_language=result.detected_language,
        confidence=result.confidence,
        translated_text=result.translated_text,
        audio_duration_ms=audio_duration_ms,
        processing_ms=processing_ms,
    )
