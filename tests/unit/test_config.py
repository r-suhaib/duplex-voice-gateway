"""Unit tests for shared.config.Settings."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from shared.config import Settings, get_settings


def test_default_settings_are_cpu_first() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.APP_ENV == "local"
    assert settings.INFERENCE_MODE == "mock"
    assert settings.MOCK_STEP_DELAY_MS == 10
    assert settings.LOG_LEVEL == "INFO"
    assert settings.AUDIO_SAMPLE_RATE == 16000
    assert settings.AUDIO_CHANNELS == 1
    assert settings.AUDIO_SAMPLE_WIDTH_BYTES == 2
    assert settings.AUDIO_FRAME_MS == 32
    assert settings.MAX_UTTERANCE_SECONDS == 30
    assert Path("/workspace/models") == settings.MODEL_CACHE_DIR
    assert settings.HF_HUB_OFFLINE is False
    assert settings.QDRANT_URL == "http://localhost:6333"
    assert settings.QDRANT_COLLECTION == "uk_banking_regulation"


def test_settings_load_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("INFERENCE_MODE", "live")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setenv("HF_HUB_OFFLINE", "true")
    monkeypatch.setenv("MAX_UTTERANCE_SECONDS", "45")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.APP_ENV == "production"
    assert settings.INFERENCE_MODE == "live"
    assert settings.LOG_LEVEL == "WARNING"
    assert settings.HF_HUB_OFFLINE is True
    assert settings.MAX_UTTERANCE_SECONDS == 45


def test_invalid_inference_mode_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, INFERENCE_MODE="gpu")  # type: ignore[arg-type,call-arg]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("AUDIO_SAMPLE_RATE", -16000),
        ("AUDIO_SAMPLE_RATE", 0),
        ("AUDIO_CHANNELS", 0),
        ("AUDIO_CHANNELS", -1),
        ("AUDIO_SAMPLE_WIDTH_BYTES", -2),
        ("AUDIO_FRAME_MS", -32),
        ("MAX_UTTERANCE_SECONDS", -10),
        ("MAX_UTTERANCE_SECONDS", 0),
    ],
)
def test_non_positive_audio_limits_raise_validation_error(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})  # type: ignore[arg-type,call-arg]


def test_negative_mock_step_delay_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, MOCK_STEP_DELAY_MS=-1)  # type: ignore[call-arg]


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    try:
        monkeypatch.setenv("INFERENCE_MODE", "mock")
        first = get_settings()
        monkeypatch.setenv("INFERENCE_MODE", "live")
        second = get_settings()

        assert first is second
        assert second.INFERENCE_MODE == "mock"
    finally:
        get_settings.cache_clear()
