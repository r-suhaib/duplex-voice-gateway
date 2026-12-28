"""Core gateway utilities (logging, audio decoding, orchestration helpers)."""

from app.core.audio import (
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_AUDIO_UPLOAD_BYTES,
    AudioDecodeError,
    AudioPayloadTooLargeError,
    UnsupportedAudioFormatError,
    decode_audio_to_pcm16,
    validate_audio_extension,
)
from app.core.logging import (
    bind_trace_context,
    clear_trace_context,
    configure_logging,
    get_logger,
    new_trace_id,
)

__all__ = [
    "ALLOWED_AUDIO_EXTENSIONS",
    "MAX_AUDIO_UPLOAD_BYTES",
    "AudioDecodeError",
    "AudioPayloadTooLargeError",
    "UnsupportedAudioFormatError",
    "bind_trace_context",
    "clear_trace_context",
    "configure_logging",
    "decode_audio_to_pcm16",
    "get_logger",
    "new_trace_id",
    "validate_audio_extension",
]
