"""Zero-disk, in-memory audio decoding and resampling utilities powered by PyAV."""

import io
from pathlib import Path

import av

ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".m4a", ".opus"})
MAX_AUDIO_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB
PCM_SAMPLE_WIDTH_BYTES: int = 2  # 16-bit signed little-endian PCM


class AudioDecodeError(ValueError):
    """Raised when uploaded audio bytes cannot be decoded into valid PCM."""


class UnsupportedAudioFormatError(ValueError):
    """Raised when an uploaded audio file uses an unsupported extension."""


class AudioPayloadTooLargeError(ValueError):
    """Raised when an uploaded audio file exceeds the configured byte cap."""


def validate_audio_extension(filename: str | None) -> str:
    """Validate and return the lowercase file extension for an audio upload."""
    if not filename:
        raise UnsupportedAudioFormatError("Missing filename; expected one of: .wav, .m4a, .opus.")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise UnsupportedAudioFormatError(
            f"Unsupported audio format {suffix or '<none>'!r}. Allowed formats: {allowed}."
        )
    return suffix


def decode_audio_to_pcm16(
    payload: bytes,
    *,
    target_rate: int = 16000,
    max_bytes: int = MAX_AUDIO_UPLOAD_BYTES,
) -> tuple[bytes, float]:
    """Decode compressed or WAV audio bytes strictly in RAM to 16-bit mono PCM.

    Returns ``(pcm_bytes, duration_ms)`` without touching the filesystem.
    """
    if not payload:
        raise AudioDecodeError("Audio payload is empty.")
    if len(payload) > max_bytes:
        raise AudioPayloadTooLargeError(
            f"Audio payload exceeds maximum allowed size of {max_bytes} bytes."
        )

    resampler = av.AudioResampler(format="s16", layout="mono", rate=target_rate)
    pcm_buffer = bytearray()

    try:
        with av.open(io.BytesIO(payload), mode="r") as container:
            if not container.streams.audio:
                raise AudioDecodeError("Uploaded file does not contain an audio stream.")

            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    pcm_buffer.extend(resampled.to_ndarray().tobytes())

            # Flush any samples buffered inside the resampler.
            for resampled in resampler.resample(None):
                pcm_buffer.extend(resampled.to_ndarray().tobytes())
    except AudioDecodeError:
        raise
    except av.FFmpegError as exc:
        raise AudioDecodeError(f"Failed to decode audio stream: {exc}") from exc

    if not pcm_buffer:
        raise AudioDecodeError("Decoded audio stream produced zero samples.")

    num_samples = len(pcm_buffer) / PCM_SAMPLE_WIDTH_BYTES
    duration_ms = (num_samples / target_rate) * 1000.0
    return bytes(pcm_buffer), duration_ms
